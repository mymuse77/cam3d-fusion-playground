import { MAX_CAMS } from '../utils/multiProjector.js';
import { GLSL_CAMERA_MODEL } from './injectMultiProjection.js';

/**
 * 生成按槽位静态下标分发的采样函数（GLSL ES 3.0 不允许用循环变量索引采样器数组）
 */
export function glslSlotSampler(fnName, uniformName, retType, swizzle) {
  const branches = Array.from({ length: MAX_CAMS }, (_, i) => {
    const head = i === 0 ? 'if (idx == 0)' : i === MAX_CAMS - 1 ? 'else' : `else if (idx == ${i})`;
    return `    ${head} return textureLod(${uniformName}[${i}], uv, 0.0).${swizzle};`;
  });
  return `  ${retType} ${fnName}(int idx, vec2 uv) {\n${branches.join('\n')}\n  }`;
}

export const SCREEN_QUAD_VERT = `
  varying vec2 vUv;
  void main() {
    vUv = uv;
    gl_Position = vec4(position.xy, 0.0, 1.0);
  }
`;

/**
 * 抠像阶段 A：逐像素前景置信度 (R)、地面投影暗影标记 (G) 与深色歧义标记 (B)
 * 背景差分 + 曝光增益补偿；存在离线 AI 实例分割掩膜时按三分图 (Trimap) 融合：
 * 语义掩膜通常比真实轮廓松一圈，直接取并集会带出一圈地面光晕，
 * 因此掩膜之外判为确定背景（去噪点与远处阴影），掩膜之内由背景差分决定精确轮廓，
 * 其中掩膜腐蚀后的内核区域大幅降低差分门限以补全同色衣物破洞
 * （不直接判为前景：掩膜常把脚下阴影一并圈入，内核里完全没有差异的像素仍是地面）
 */
export const MATTE_RAW_FRAG = `
  uniform sampler2D uVideo;
  uniform sampler2D uBg;
  uniform sampler2D uMask;
  uniform vec4 uMaskTile;   // (offsetX, offsetY, scaleX, scaleY)
  uniform vec2 uMaskTexel;
  uniform float uTrimapPx;  // 三分图过渡带半宽（掩膜像素）
  uniform float uHasMask;
  uniform float uGain;
  uniform float uKey;
  varying vec2 vUv;

  float maskTap(vec2 offPx) {
    vec2 lo = uMaskTile.xy + 0.5 * uMaskTexel;
    vec2 hi = uMaskTile.xy + uMaskTile.zw - 0.5 * uMaskTexel;
    return texture2D(uMask, clamp(uMaskTile.xy + vUv * uMaskTile.zw + offPx * uMaskTexel, lo, hi)).g;
  }

  void main() {
    // VideoTexture 以原始 sRGB 上传；背景底图经硬件解码为 Linear，需转回 sRGB 后再比较
    vec3 fg = texture2D(uVideo, vUv).rgb;
    vec3 bg = clamp(pow(max(textureLod(uBg, vUv, 0.0).rgb, vec3(0.0)), vec3(1.0 / 2.2)) * uGain, 0.0, 1.0);

    float maxDiff = max(abs(fg.r - bg.r), max(abs(fg.g - bg.g), abs(fg.b - bg.b)));
    float lumFg = dot(fg, vec3(0.299, 0.587, 0.114));
    float lumBg = dot(bg, vec3(0.299, 0.587, 0.114));
    float chromaDiff = abs((fg.r - lumFg) - (bg.r - lumBg)) + abs((fg.b - lumFg) - (bg.b - lumBg));

    float conf = smoothstep(uKey * 0.85, uKey * 0.85 + 0.065, maxDiff);
    // 连续软化暗影与深色歧义权重（消除二值临界跳变引发的 30Hz 噪点闪烁）
    float lowChroma = 1.0 - smoothstep(0.032, 0.062, chromaDiff);
    float ratio = lumFg / max(lumBg, 0.02);
    float inShadowBand = smoothstep(0.46, 0.56, ratio) * (1.0 - smoothstep(0.89, 0.96, ratio));
    float shadow = conf * lowChroma * inShadowBand;
    float dark = conf * lowChroma * (1.0 - smoothstep(0.46, 0.56, ratio));

    if (uHasMask > 0.5) {
      float r = uTrimapPx;
      float d = r * 0.7071;
      float ai = maskTap(vec2(0.0));
      float t0 = maskTap(vec2(r, 0.0)), t1 = maskTap(vec2(-r, 0.0)), t2 = maskTap(vec2(0.0, r)), t3 = maskTap(vec2(0.0, -r));
      float t4 = maskTap(vec2(d, d)), t5 = maskTap(vec2(-d, d)), t6 = maskTap(vec2(d, -d)), t7 = maskTap(vec2(-d, -d));
      float core = min(ai, min(min(min(t0, t1), min(t2, t3)), min(min(t4, t5), min(t6, t7))));
      // 方案一：AI 掩膜确认的人体区直接 100% 实心保底，绝不再乘背景色差 maxDiff 导致撞色衣服破洞
      float aiSolid = smoothstep(0.30, 0.62, ai);
      float gate = smoothstep(0.14, 0.50, ai);
      float sure = smoothstep(0.28, 0.65, core);
      conf = max(aiSolid, gate * conf * 0.85);
      // 解除内核区暗影/深色误杀：保护黑鞋、深色裤腿与黑色机器人不被地面暗影规则擦除
      shadow = shadow * gate * (1.0 - sure);
      dark = dark * gate * (1.0 - sure);
    }
    gl_FragColor = vec4(conf, shadow, dark, 1.0);
  }
`;

/**
 * 抠像阶段 B：形态学精修 + 3x3 高斯抗锯齿 + 运动自适应时域稳像，输出抠像图集
 * R = 精细抠像（内部小洞桥接 + 抗锯齿与时域去抖，决定最终轮廓 Alpha）
 * G = 支撑抠像（成片前景略微外扩并滤除孤立噪点，用于跨相机一致性表决）
 * B = 暗影标记，A = 深色歧义标记
 */
export const MATTE_REFINE_FRAG = `
  uniform sampler2D uRaw;
  uniform sampler2D uPrevAtlas;
  uniform vec4 uTileRect;   // 图集内瓦片 (offsetX, offsetY, sizeX, sizeY)
  uniform vec2 uTexel;
  uniform float uDilatePx;
  uniform float uTemporalBlend;
  varying vec2 vUv;

  vec2 tap(vec2 offPx) {
    vec2 uv = uTileRect.xy + vUv * uTileRect.zw + offPx * uTexel;
    uv = clamp(uv, uTileRect.xy + 0.5 * uTexel, uTileRect.xy + uTileRect.zw - 0.5 * uTexel);
    return texture2D(uRaw, uv).rg;
  }

  void main() {
    float r1 = uDilatePx * 0.5;
    float r2 = uDilatePx;
    float d1 = r1 * 0.7071;
    float d2 = r2 * 0.7071;

    vec2 tileUv = uTileRect.xy + vUv * uTileRect.zw;
    vec3 c = texture2D(uRaw, tileUv).rgb;
    vec2 e1 = tap(vec2(r1, 0.0)), w1 = tap(vec2(-r1, 0.0)), n1 = tap(vec2(0.0, r1)), s1 = tap(vec2(0.0, -r1));
    vec2 e2 = tap(vec2(r2, 0.0)), w2 = tap(vec2(-r2, 0.0)), n2 = tap(vec2(0.0, r2)), s2 = tap(vec2(0.0, -r2));
    vec2 a1 = tap(vec2(d1, d1)), b1 = tap(vec2(-d1, d1)), g1 = tap(vec2(d1, -d1)), h1 = tap(vec2(-d1, -d1));
    vec2 a2 = tap(vec2(d2, d2)), b2 = tap(vec2(-d2, d2)), g2 = tap(vec2(d2, -d2)), h2 = tap(vec2(-d2, -d2));

    // 1-texel 3x3 高斯抗锯齿（tap 入参为像素偏移，直接传 1.0 像素步长）
    float aaN = tap(vec2(0.0, 1.0)).r, aaS = tap(vec2(0.0, -1.0)).r;
    float aaE = tap(vec2(1.0, 0.0)).r, aaW = tap(vec2(-1.0, 0.0)).r;
    float aaNE = tap(vec2(1.0, 1.0)).r, aaNW = tap(vec2(-1.0, 1.0)).r;
    float aaSE = tap(vec2(1.0, -1.0)).r, aaSW = tap(vec2(-1.0, -1.0)).r;
    float aaAlpha = (c.r * 4.0 + (aaN + aaS + aaE + aaW) * 2.0 + (aaNE + aaNW + aaSE + aaSW)) / 16.0;

    float hBridge = min(max(w1.r, w2.r), max(e1.r, e2.r));
    float vBridge = min(max(s1.r, s2.r), max(n1.r, n2.r));
    float sharp = max(aaAlpha, smoothstep(0.45, 0.85, max(hBridge, vBridge)));

    // 运动自适应时域稳像：静止或微幅噪点边缘混合上一帧平滑结果，显著变化边缘立即放行防拖尾
    if (uTemporalBlend > 0.001) {
      float prevSharp = texture2D(uPrevAtlas, tileUv).r;
      float diff = abs(sharp - prevSharp);
      float adapt = uTemporalBlend * (1.0 - smoothstep(0.32, 0.62, diff));
      sharp = mix(sharp, prevSharp, adapt);
    }

    // 取邻域占比而非最大值：成片前景向外扩，孤立噪点与细线（压缩噪声、地面标线边缘）被滤除
    vec2 sum1 = e1 + w1 + n1 + s1 + a1 + b1 + g1 + h1;
    vec2 sum2 = e2 + w2 + n2 + s2 + a2 + b2 + g2 + h2;
    float support = smoothstep(0.12, 0.3, (c.r + sum1.r + sum2.r) / 17.0);

    gl_FragColor = vec4(sharp, support, c.g, c.b);
  }
`;

/**
 * 抠像图集采样（需要 uMatteAtlas / uAtlasGrid / uAtlasPad）
 */
export const GLSL_SAMPLE_MATTE = `
  vec4 sampleMatte(int idx, vec2 uv) {
    int cols = int(uAtlasGrid.x);
    int row = idx / cols;
    vec2 cell = vec2(float(idx - row * cols), float(row));
    return textureLod(uMatteAtlas, (cell + clamp(uv, uAtlasPad, 1.0 - uAtlasPad)) / uAtlasGrid, 0.0);
  }
`;

/**
 * 静态场景遮挡判定（需要 uProjProjectionMatrix 与 sampleDepthSlot）：
 * 该点是否被静态场景挡住（线性深度比较，偏移随距离增长，避免透视深度在远处失去分辨力）
 */
export const GLSL_STATIC_OCCLUDED = `
  bool staticOccluded(int i, vec4 viewPos) {
    mat4 pm = uProjProjectionMatrix[i];
    vec4 clip = pm * viewPos;
    vec3 ndc = clip.xyz / clip.w;
    vec2 duv = ndc.xy * 0.5 + 0.5;
    if (duv.x < 0.0 || duv.x > 1.0 || duv.y < 0.0 || duv.y > 1.0) return false;
    float sceneDist = pm[3][2] / (sampleDepthSlot(i, duv) * 2.0 - 1.0 + pm[2][2]);
    return -viewPos.z > sceneDist + 0.12 + 0.01 * sceneDist;
  }
`;

export const MAX_TARGETS = 24;

export const CARD_VERT = `
  uniform float uCardBow;
  varying vec3 vWorldPos;
  varying vec2 vUv;
  void main() {
    vUv = uv;
    vec3 pos = position;
    // 微弧度竖直柱面浮雕：躯干中轴向观察/主相机侧自然微凸，边缘锚定原平面，降低跨大基线相机切换视差
    float arch = cos(clamp(pos.x / 0.42, -1.0, 1.0) * 1.5707963);
    pos.z += uCardBow * arch;
    vec4 wp = modelMatrix * vec4(pos, 1.0);
    vWorldPos = wp.xyz;
    gl_Position = projectionMatrix * viewMatrix * wp;
  }
`;

/**
 * 自由视点前景片元着色器：
 * 面片上每个三维点按真实标定参数回投到各路相机，取实时视频颜色与抠像 Alpha，
 * 再按 CPU 为该目标选定的主相机（及切换时淡出的前一路相机）权重着色，其余相机只在主相机弃权处补全。
 * 借助全部目标的三维位置做像素归属判定：某路相机的视线若先穿过别的目标，该像素拍到的其实是别人，
 * 此时该相机对这一点弃权，由其他相机补全，从而消除目标之间相互串入的重影。
 */
export const CARD_FRAG = `
  #define MAX_CAMS ${MAX_CAMS}
  #define MAX_TARGETS ${MAX_TARGETS}

  uniform int uActiveCams;
  uniform sampler2D uLiveTex[MAX_CAMS];
  uniform float uLiveOn[MAX_CAMS];
  uniform sampler2D uDepthMap[MAX_CAMS];
  uniform sampler2D uMatteAtlas;
  uniform vec2 uAtlasGrid;   // (列数, 行数)
  uniform vec2 uAtlasPad;    // 瓦片内半像素留边
  uniform mat4 uProjViewMatrix[MAX_CAMS];
  uniform mat4 uProjProjectionMatrix[MAX_CAMS];
  uniform vec3 uProjCamPos[MAX_CAMS];
  uniform vec4 uIntrinsics[MAX_CAMS];
  uniform vec4 uDistortion[MAX_CAMS];
  uniform vec4 uColorAdjust[MAX_CAMS];
  uniform vec3 uColorGain[MAX_CAMS];
  uniform float uLiveGain[MAX_CAMS];   // 实时视频相对静态底图的动态曝光漂移比
  uniform float uCamWeight[MAX_CAMS];  // 每路相机在本面片上的着色权重（由 CPU 按目标选定主相机并随时间淡入淡出）
  uniform float uSupportRadius;  // 一致性表决的空间容差（米）
  uniform vec4 uTargets[MAX_TARGETS];        // 全部目标 (x, 脚底 y, z, 躯干半径)
  uniform float uTargetHeights[MAX_TARGETS]; // 目标高度；<= 0 表示该目标定位不够可靠，不参与像素归属判定
  uniform int uTargetCount;
  uniform int uSelf;             // 本面片对应的目标下标
  uniform float uCardWidth;
  uniform float uCardHeight;
  uniform vec2 uCardNormal;      // 竖直面片的水平法向 (x, z)
  uniform float uFlat;           // 1 = 低矮目标的水平面片（盖在目标顶面高度）
  uniform float uFadeOpacity;    // 淡入透明度包络
  varying vec3 vWorldPos;
  varying vec2 vUv;

  ${GLSL_CAMERA_MODEL}
${glslSlotSampler('sampleLiveSlot', 'uLiveTex', 'vec3', 'rgb')}
${glslSlotSampler('sampleDepthSlot', 'uDepthMap', 'float', 'r')}

${GLSL_SAMPLE_MATTE}
${GLSL_STATIC_OCCLUDED}

  // 该相机在此处拍到的是否其实是别的目标（视线穿过了另一目标的躯干柱体）：
  // 返回 2 = 该目标的躯干挡在前面，或此点已超出本目标躯干范围，像素归对方；
  // 返回 1 = 此点位于本目标躯干范围内但视线擦过对方，归属存疑（躯干柱体内的空隙会透出后面的人）；
  // 返回 0 = 视线上没有其他目标
  int claimedByOther(vec3 camPos, vec3 p, bool insideSelfBody) {
    vec2 origin = camPos.xz;
    vec2 dir = p.xz - origin;
    float len2 = max(dot(dir, dir), 1e-6);
    float len = sqrt(len2);
    int result = 0;
    for (int j = 0; j < MAX_TARGETS; j++) {
      if (j >= uTargetCount) break;
      if (j == uSelf || uTargetHeights[j] <= 0.0) continue;
      vec4 tg = uTargets[j];
      float s = dot(tg.xz - origin, dir) / len2;   // 视线参数：0 在相机处，1 在本点处
      if (s <= 0.02) continue;
      // 四肢会伸出躯干柱体：柱体外扩一圈内都视为可能拍到对方
      float gap = distance(origin + dir * s, tg.xz);
      if (gap > tg.w + 0.2) continue;
      float yAt = camPos.y + (p.y - camPos.y) * s;
      if (yAt < tg.y || yAt > tg.y + uTargetHeights[j]) continue;
      bool inFront = (1.0 - s) * len > tg.w;
      if (!insideSelfBody || (inFront && gap <= tg.w)) return 2;
      result = 1;
    }
    return result;
  }

  // 该相机在容差范围内是否也看到了前景：容忍多路视频不同步、标定误差与落脚点误差
  float nearbySupport(int i, vec2 uv, float dist, float low) {
    vec4 mc = sampleMatte(i, uv);
    float best = mc.g * (1.0 - mc.b * low);
    if (best >= 0.5) return best;
    vec2 r = uSupportRadius * uIntrinsics[i].xy / dist;
    for (int k = 1; k <= 2; k++) {
      float f = float(k) * 0.5;
      vec4 m0 = sampleMatte(i, uv + vec2(r.x * f, 0.0));
      vec4 m1 = sampleMatte(i, uv - vec2(r.x * f, 0.0));
      vec4 m2 = sampleMatte(i, uv + vec2(0.0, r.y * f));
      vec4 m3 = sampleMatte(i, uv - vec2(0.0, r.y * f));
      best = max(best, max(max(m0.g * (1.0 - m0.b * low), m1.g * (1.0 - m1.b * low)),
                           max(m2.g * (1.0 - m2.b * low), m3.g * (1.0 - m3.b * low))));
    }
    return best;
  }

  void main() {
    vec3 p = vWorldPos;
    float heightAboveFoot = vUv.y * uCardHeight;

    // 面片大部分区域是空的：先用每路一次抠像采样快速判断，任何相机都没看到前景就直接丢弃
    bool anyForeground = false;
    for (int i = 0; i < MAX_CAMS; i++) {
      if (i >= uActiveCams) break;
      if (uLiveOn[i] < 0.5) continue;
      vec4 viewPos = uProjViewMatrix[i] * vec4(p, 1.0);
      if (viewPos.z >= -0.05) continue;
      vec2 uv = computeDistortedUV(viewPos.xyz, uIntrinsics[i], uDistortion[i]);
      if (uv.x <= 0.0 || uv.x >= 1.0 || uv.y <= 0.0 || uv.y >= 1.0) continue;
      if (sampleMatte(i, uv).r > 0.02) {
        anyForeground = true;
        break;
      }
    }
    if (!anyForeground) discard;
    // 是否位于本目标躯干范围内：范围外的近地面深色像素按接触阴影/地面倒影处理
    float bodyRadius = uTargets[uSelf].w;
    float lateral = uFlat > 0.5 ? length(vUv - 0.5) * uCardWidth : abs(vUv.x - 0.5) * uCardWidth;
    float inBody = 1.0 - smoothstep(bodyRadius, bodyRadius + 0.08, lateral);

    vec3 accColor = vec3(0.0);
    float accAlpha = 0.0;
    float accWeight = 0.0;
    bool hasCleanPrimary = false;
    float approvalsF = 0.0;  // 归属明确且看到前景的连续共识票数
    float vetoesF = 0.0;     // 看得见这里却没看到前景的连续否决票数
    float approveWeight = 0.0;
    float vetoWeight = 0.0;

    for (int i = 0; i < MAX_CAMS; i++) {
      if (i >= uActiveCams) break;
      if (uLiveOn[i] < 0.5) continue;

      vec4 viewPos = uProjViewMatrix[i] * vec4(p, 1.0);
      if (viewPos.z >= -0.05) continue;
      vec2 uv = computeDistortedUV(viewPos.xyz, uIntrinsics[i], uDistortion[i]);
      if (uv.x <= 0.0 || uv.x >= 1.0 || uv.y <= 0.0 || uv.y >= 1.0) continue;
      if (staticOccluded(i, viewPos)) continue;
      int claim = claimedByOther(uProjCamPos[i], p, inBody > 0.5);
      if (claim == 2) continue;

      vec3 toCam = normalize(uProjCamPos[i] - p);
      float camW = uCamWeight[i];

      // 地面上的影子被该相机"画"到竖直面片上的高度随俯角增大而升高，据此确定暗影剔除区
      // （水平面片本身就贴近地面，不做此处理）
      float shadowTop = clamp(0.7 * toCam.y / max(length(toCam.xz), 1e-3), 0.3, 1.2);
      float low = (1.0 - uFlat) * (1.0 - smoothstep(shadowTop * 0.6, shadowTop, heightAboveFoot));

      // 视线几乎贴着面片掠过（含近乎垂直俯拍竖直面片）的相机会把画面拉成长条，不参与着色
      float facing = uFlat > 0.5 ? abs(toCam.y) : abs(dot(toCam.xz, uCardNormal));
      float frontal = smoothstep(0.3, 0.55, facing);

      // 主相机（及交叉淡化过渡中的前主相机）且视线未擦过他人：独占完整呈现全身轮廓，不再被副相机的视差反对票削断四肢
      if (camW >= 0.05 && claim == 0) {
        if (frontal <= 0.0) continue;
        vec4 matte = sampleMatte(i, uv);
        float alpha = matte.r * (1.0 - matte.b * low) * (1.0 - matte.a * low * (1.0 - inBody));
        if (alpha <= 0.02) {
          vetoesF += 1.0;
          vetoWeight += camW;
          continue;
        }

        hasCleanPrimary = true;
        float w = frontal * camW;
        vec3 liveSrgb = clamp(sampleLiveSlot(i, uv) / max(uLiveGain[i], 0.5), 0.0, 1.0);
        vec3 color = pow(liveSrgb, vec3(2.2));
        color = applyColorAdjust(color, uColorAdjust[i]) * uColorGain[i];

        accColor += color * (w * alpha);
        accAlpha += w * alpha;
        accWeight += w;
        continue;
      }

      float sup = nearbySupport(i, uv, -viewPos.z, low);
      float agree = smoothstep(0.25, 0.72, sup);
      float disagree = 1.0 - agree;
      if (claim == 0) {
        approvalsF += agree;
        approveWeight += camW * agree;
      }
      vetoesF += disagree;
      vetoWeight += camW * disagree;
      if (agree < 0.05 || frontal <= 0.0) continue;

      float w = frontal * camW * agree;
      vec4 matte = sampleMatte(i, uv);
      float alpha = matte.r * (1.0 - matte.b * low) * (1.0 - matte.a * low * (1.0 - inBody));

      // 先抵消当前帧相对静态底图的自动曝光波动，再套用跨相机统一色彩增益，确保人物与脚下底图及邻镜无缝融合
      vec3 liveSrgb = clamp(sampleLiveSlot(i, uv) / max(uLiveGain[i], 0.5), 0.0, 1.0);
      vec3 color = pow(liveSrgb, vec3(2.2));
      color = applyColorAdjust(color, uColorAdjust[i]) * uColorGain[i];

      accColor += color * (w * alpha);
      accAlpha += w * alpha;
      accWeight += w;
    }

    if (accWeight <= 0.0) discard;
    float alpha;
    if (hasCleanPrimary) {
      alpha = smoothstep(0.08, 0.55, accAlpha / accWeight) * uFadeOpacity;
    } else {
      float totalVotes = approvalsF + vetoesF;
      if (totalVotes <= 1e-4) discard;
      float voteRatio = approvalsF / totalVotes;
      float wRatio = approveWeight / max(approveWeight + vetoWeight, 1e-4);
      float effConsensus = mix(voteRatio, max(voteRatio, wRatio * 0.85), inBody * 0.5);
      float gateLo = mix(0.46, 0.36, inBody);
      float consensusAlpha = smoothstep(gateLo, gateLo + 0.18, effConsensus);
      alpha = smoothstep(0.10, 0.68, accAlpha / accWeight) * consensusAlpha * uFadeOpacity;
    }
    if (alpha < 0.02) discard;

    gl_FragColor = vec4(accColor / max(accAlpha, 1e-30), alpha);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`;

/**
 * 接触阴影顶点着色器：在顶点阶段查询各路抠像，确认目标躯干位置确实有前景才显示阴影，
 * 避免误检轨迹在空地上留下孤零零的影子
 */
export const CONTACT_SHADOW_VERT = `
  #define MAX_CAMS ${MAX_CAMS}

  uniform int uActiveCams;
  uniform float uLiveOn[MAX_CAMS];
  uniform sampler2D uMatteAtlas;
  uniform vec2 uAtlasGrid;
  uniform vec2 uAtlasPad;
  uniform mat4 uProjViewMatrix[MAX_CAMS];
  uniform vec4 uIntrinsics[MAX_CAMS];
  uniform vec4 uDistortion[MAX_CAMS];
  uniform vec3 uFoot;
  uniform float uBodyHeight;
  varying vec2 vUv;
  varying float vPresence;

  ${GLSL_CAMERA_MODEL}

  float supportAt(int idx, vec2 uv) {
    int cols = int(uAtlasGrid.x);
    int row = idx / cols;
    vec2 cell = vec2(float(idx - row * cols), float(row));
    return textureLod(uMatteAtlas, (cell + clamp(uv, uAtlasPad, 1.0 - uAtlasPad)) / uAtlasGrid, 0.0).g;
  }

  void main() {
    int seenFg = 0;
    int seenEmpty = 0;
    for (int i = 0; i < MAX_CAMS; i++) {
      if (i >= uActiveCams) break;
      if (uLiveOn[i] < 0.5) continue;
      bool inView = false;
      float best = 0.0;
      for (int k = 0; k < 3; k++) {
        vec3 q = uFoot + vec3(0.0, uBodyHeight * (0.3 + 0.25 * float(k)), 0.0);
        vec4 viewPos = uProjViewMatrix[i] * vec4(q, 1.0);
        if (viewPos.z >= -0.05) continue;
        vec2 uv = computeDistortedUV(viewPos.xyz, uIntrinsics[i], uDistortion[i]);
        if (uv.x <= 0.0 || uv.x >= 1.0 || uv.y <= 0.0 || uv.y >= 1.0) continue;
        inView = true;
        best = max(best, supportAt(i, uv));
      }
      if (!inView) continue;
      if (best >= 0.5) seenFg++; else seenEmpty++;
    }
    vPresence = (seenFg > 0 && seenFg >= seenEmpty) ? 1.0 : 0.0;

    vUv = uv;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;

export const CONTACT_SHADOW_FRAG = `
  uniform float uStrength;
  varying vec2 vUv;
  varying float vPresence;
  void main() {
    if (vPresence < 0.5) discard;
    float r = length(vUv - 0.5) * 2.0;
    float falloff = 1.0 - smoothstep(0.0, 1.0, r);
    gl_FragColor = vec4(vec3(0.0), falloff * falloff * uStrength);
  }
`;
