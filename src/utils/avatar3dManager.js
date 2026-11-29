import * as THREE from 'three';

const WORKER_PALETTES = [
  { hat: 0xf97316, shirt: 0xf1f5f9, pants: 0xc2410c }, // 白衣橙帽红棕裤 (如 #350)
  { hat: 0xeab308, shirt: 0xf8fafc, pants: 0x0d9488 }, // 白衣黄帽青绿裤 (如 #625)
  { hat: 0x64748b, shirt: 0x94a3b8, pants: 0x1d4ed8 }, // 灰帽灰衣蓝背带裤 (如 #699)
  { hat: 0xf97316, shirt: 0xe2e8f0, pants: 0x334155 }  // 工装灰裤
];

function normalizeAngleDiff(a) {
  while (a > Math.PI) a -= Math.PI * 2;
  while (a < -Math.PI) a += Math.PI * 2;
  return a;
}

/**
 * 3D 立体数字替身呈现器（方向 B / 自适应融合的远视角替身）：
 * 只负责按传入的 3D 轨迹列表在真实 3D 坐标驱动（轨迹来源、标签与光环由调用方处理）：
 * - 普通工人（安全帽 + 工装 + 行走摆臂迈腿骨骼动画）
 * - 人形机器人（FourierGR1T2 风格黑钛金属机身 + 青色发光面罩 + 关节步态）
 * - AGV 搬运车（工业黄低矮底盘 + 激光雷达防撞条 + 警示灯）
 * 360° 任意视角零透视畸变、零抠像残缺。
 */
export class Avatar3DManager {
  constructor() {
    this.group = new THREE.Group();
    this.group.name = 'Avatar3DGroup';
    this.group.userData.excludeFromDepth = true;
    this.visible = false;
    this.group.visible = false;

    this._entities = new Map(); // key -> { root, cls, limbs, materials, opacity, prevX, prevZ, yaw, walkPhase, lastSeenMs }
  }

  setVisible(visible) {
    this.visible = visible;
    this.group.visible = visible;
  }

  clear() {
    this._clearEntities();
  }

  _clearEntities() {
    for (const ent of this._entities.values()) {
      this.group.remove(ent.root);
    }
    this._entities.clear();
  }

  _stdMat(color, rough = 0.65, metal = 0.08, emissive = 0x000000, emissiveIntensity = 0.0) {
    const m = new THREE.MeshStandardMaterial({
      color,
      roughness: rough,
      metalness: metal,
      emissive,
      emissiveIntensity
    });
    m.userData.skipProjection = true;
    return m;
  }

  _buildWorkerAvatar(numId) {
    const pal = WORKER_PALETTES[Math.abs(numId) % WORKER_PALETTES.length];
    const body = new THREE.Group();

    const matSkin = this._stdMat(0xe5b899, 0.72, 0.02);
    const matHat = this._stdMat(pal.hat, 0.35, 0.12);
    const matShirt = this._stdMat(pal.shirt, 0.75, 0.05);
    const matPants = this._stdMat(pal.pants, 0.78, 0.05);
    const matShoe = this._stdMat(0x1e293b, 0.80, 0.10);

    // 躯干与骨盆
    const torso = new THREE.Mesh(new THREE.CapsuleGeometry(0.165, 0.34, 8, 14), matShirt);
    torso.position.y = 1.15;
    body.add(torso);

    const pelvis = new THREE.Mesh(new THREE.CylinderGeometry(0.155, 0.145, 0.16, 14), matPants);
    pelvis.position.y = 0.88;
    body.add(pelvis);

    // 头部 + 安全帽
    const head = new THREE.Mesh(new THREE.SphereGeometry(0.115, 16, 14), matSkin);
    head.position.y = 1.54;
    body.add(head);

    const hatDome = new THREE.Mesh(
      new THREE.SphereGeometry(0.126, 16, 12, 0, Math.PI * 2, 0, Math.PI * 0.55),
      matHat
    );
    hatDome.position.y = 1.56;
    body.add(hatDome);

    const hatBrim = new THREE.Mesh(new THREE.CylinderGeometry(0.145, 0.145, 0.018, 16), matHat);
    hatBrim.position.set(0, 1.56, 0.018);
    body.add(hatBrim);

    // 四肢关节枢轴
    const makeArm = (side) => {
      const pivot = new THREE.Group();
      pivot.position.set(side * 0.215, 1.34, 0);
      const arm = new THREE.Mesh(new THREE.CapsuleGeometry(0.052, 0.38, 6, 10), matShirt);
      arm.position.y = -0.22;
      const hand = new THREE.Mesh(new THREE.SphereGeometry(0.05, 10, 10), matSkin);
      hand.position.y = -0.44;
      pivot.add(arm, hand);
      body.add(pivot);
      return pivot;
    };

    const makeLeg = (side) => {
      const pivot = new THREE.Group();
      pivot.position.set(side * 0.095, 0.84, 0);
      const leg = new THREE.Mesh(new THREE.CapsuleGeometry(0.068, 0.56, 6, 12), matPants);
      leg.position.y = -0.36;
      const shoe = new THREE.Mesh(new THREE.BoxGeometry(0.12, 0.08, 0.22), matShoe);
      shoe.position.set(0, -0.78, 0.035);
      pivot.add(leg, shoe);
      body.add(pivot);
      return pivot;
    };

    return {
      body,
      limbs: {
        armL: makeArm(-1),
        armR: makeArm(1),
        legL: makeLeg(-1),
        legR: makeLeg(1)
      },
      baseHeight: 1.72
    };
  }

  _buildRobotAvatar() {
    const body = new THREE.Group();
    const matArmor = this._stdMat(0x1f242d, 0.28, 0.78);
    const matJoint = this._stdMat(0x475569, 0.38, 0.85);
    const matVisor = this._stdMat(0x22d3ee, 0.15, 0.2, 0x06b6d4, 1.4);
    const matCore = this._stdMat(0xf97316, 0.2, 0.3, 0xea580c, 1.1);

    // 装甲胸腔 + 纤细机械腰 + 髋关节
    const chest = new THREE.Mesh(new THREE.BoxGeometry(0.36, 0.34, 0.22), matArmor);
    chest.position.y = 1.22;
    body.add(chest);

    const core = new THREE.Mesh(new THREE.CylinderGeometry(0.045, 0.045, 0.23, 14), matCore);
    core.rotation.x = Math.PI / 2;
    core.position.set(0, 1.24, 0.01);
    body.add(core);

    const waist = new THREE.Mesh(new THREE.CylinderGeometry(0.085, 0.105, 0.18, 12), matJoint);
    waist.position.y = 0.97;
    body.add(waist);

    const pelvis = new THREE.Mesh(new THREE.BoxGeometry(0.28, 0.13, 0.18), matArmor);
    pelvis.position.y = 0.83;
    body.add(pelvis);

    // 头部 + 青色发光传感器面罩
    const head = new THREE.Mesh(new THREE.CapsuleGeometry(0.095, 0.08, 8, 14), matArmor);
    head.position.y = 1.52;
    body.add(head);

    const visor = new THREE.Mesh(new THREE.BoxGeometry(0.16, 0.042, 0.12), matVisor);
    visor.position.set(0, 1.53, 0.055);
    body.add(visor);

    const makeArm = (side) => {
      const pivot = new THREE.Group();
      pivot.position.set(side * 0.235, 1.35, 0);
      const shoulder = new THREE.Mesh(new THREE.SphereGeometry(0.062, 12, 10), matJoint);
      const upper = new THREE.Mesh(new THREE.CylinderGeometry(0.045, 0.04, 0.42, 10), matArmor);
      upper.position.y = -0.23;
      const hand = new THREE.Mesh(new THREE.SphereGeometry(0.048, 10, 10), matJoint);
      hand.position.y = -0.45;
      pivot.add(shoulder, upper, hand);
      body.add(pivot);
      return pivot;
    };

    const makeLeg = (side) => {
      const pivot = new THREE.Group();
      pivot.position.set(side * 0.105, 0.80, 0);
      const hip = new THREE.Mesh(new THREE.SphereGeometry(0.065, 12, 10), matJoint);
      const leg = new THREE.Mesh(new THREE.CylinderGeometry(0.058, 0.046, 0.64, 12), matArmor);
      leg.position.y = -0.36;
      const knee = new THREE.Mesh(new THREE.SphereGeometry(0.058, 10, 10), matJoint);
      knee.position.y = -0.36;
      const foot = new THREE.Mesh(new THREE.BoxGeometry(0.11, 0.065, 0.23), matJoint);
      foot.position.set(0, -0.74, 0.04);
      pivot.add(hip, leg, knee, foot);
      body.add(pivot);
      return pivot;
    };

    return {
      body,
      limbs: {
        armL: makeArm(-1),
        armR: makeArm(1),
        legL: makeLeg(-1),
        legR: makeLeg(1)
      },
      baseHeight: 1.66
    };
  }

  _buildAgvAvatar() {
    const body = new THREE.Group();
    const matDeck = this._stdMat(0xeab308, 0.35, 0.25);
    const matBumper = this._stdMat(0x1e293b, 0.65, 0.35);
    const matTop = this._stdMat(0xcbd5e1, 0.45, 0.55);
    const matBeacon = this._stdMat(0xa3e635, 0.2, 0.1, 0x84cc16, 1.3);

    const chassis = new THREE.Mesh(new THREE.BoxGeometry(0.78, 0.20, 1.28), matDeck);
    chassis.position.y = 0.15;
    body.add(chassis);

    const topPlate = new THREE.Mesh(new THREE.BoxGeometry(0.66, 0.03, 1.08), matTop);
    topPlate.position.y = 0.265;
    body.add(topPlate);

    const bumperF = new THREE.Mesh(new THREE.BoxGeometry(0.80, 0.08, 0.08), matBumper);
    bumperF.position.set(0, 0.10, 0.64);
    const bumperB = bumperF.clone();
    bumperB.position.set(0, 0.10, -0.64);
    body.add(bumperF, bumperB);

    const beacon = new THREE.Mesh(new THREE.CylinderGeometry(0.04, 0.04, 0.07, 12), matBeacon);
    beacon.position.set(0, 0.31, 0.48);
    body.add(beacon);

    return { body, limbs: null, baseHeight: 0.36 };
  }

  _getOrCreateEntity(key, cls, idLabel, x, y, z, nowMs) {
    let ent = this._entities.get(key);
    if (ent) return ent;

    const root = new THREE.Group();
    root.userData.excludeFromDepth = true;

    const numId = typeof idLabel === 'number' ? idLabel : parseInt(String(idLabel).replace(/\D/g, ''), 10) || 1;
    const built =
      cls === 'robot'
        ? this._buildRobotAvatar()
        : cls === 'agv'
          ? this._buildAgvAvatar()
          : this._buildWorkerAvatar(numId);

    root.add(built.body);
    const materials = new Set();
    built.body.traverse((o) => o.isMesh && materials.add(o.material));

    root.position.set(x, y, z);
    this.group.add(root);

    ent = {
      root,
      body: built.body,
      limbs: built.limbs,
      baseHeight: built.baseHeight,
      materials: [...materials],
      opacity: 1,
      cls,
      prevX: x,
      prevZ: z,
      yaw: 0,
      walkPhase: (numId % 7) * 0.9,
      lastSeenMs: nowMs
    };
    this._entities.set(key, ent);
    return ent;
  }

  _applyOpacity(ent, opacity) {
    const a = opacity < 0.999 ? Math.max(opacity, 0) : 1;
    if (a === ent.opacity) return;
    const toggled = (ent.opacity < 1) !== (a < 1);
    ent.opacity = a;
    for (const m of ent.materials) {
      m.opacity = a;
      m.transparent = a < 1;
      m.depthWrite = true;
      if (toggled) m.needsUpdate = true;
    }
  }

  /**
   * @param {number} dt 帧间隔（秒）
   * @param {number} nowMs
   * @param {Array<{id, cls, x, y, z, height, yaw?, hits?}>} tracks yaw 为 three.js 约定的朝向（弧度），目标几乎不动时用作朝向
   * @param {((track) => number)|null} opacityOf 每个目标的替身不透明度 0..1，null 表示全部不透明
   */
  update(dt, nowMs, tracks, opacityOf = null) {
    if (!this.visible) return;

    const items = [];
    for (const tr of tracks) {
      if ((tr.hits ?? 2) < 2) continue;
      items.push({
        key: `${tr.cls}_${tr.id}`,
        id: tr.id,
        cls: tr.cls,
        x: tr.x,
        y: tr.y,
        z: tr.z,
        height: tr.height || 1.7,
        gtYaw: tr.yaw ?? null,
        opacity: opacityOf ? opacityOf(tr) : 1
      });
    }

    const activeKeys = new Set();
    const safeDt = Math.min(Math.max(dt, 0.001), 0.1);

    for (const it of items) {
      activeKeys.add(it.key);
      const ent = this._getOrCreateEntity(it.key, it.cls, it.id, it.x, it.y, it.z, nowMs);
      ent.lastSeenMs = nowMs;
      ent.root.visible = it.opacity > 0.01;
      this._applyOpacity(ent, it.opacity);

      const vx = (it.x - ent.prevX) / safeDt;
      const vz = (it.z - ent.prevZ) / safeDt;
      const speed = Math.hypot(vx, vz);
      ent.prevX = it.x;
      ent.prevZ = it.z;

      ent.root.position.set(it.x, it.y, it.z);

      // 按真实身高微调等比缩放
      if (ent.cls !== 'agv' && ent.baseHeight > 0.5) {
        const sc = THREE.MathUtils.clamp(it.height / ent.baseHeight, 0.82, 1.18);
        ent.body.scale.setScalar(sc);
      }

      // 速度足够大时面向真实前进方向，静止时平滑对齐真值朝向
      let targetYaw = ent.yaw;
      if (speed > 0.15 && speed < 8.0) {
        targetYaw = Math.atan2(vx, vz);
      } else if (it.gtYaw !== null && it.gtYaw !== undefined) {
        targetYaw = it.gtYaw;
      }
      ent.yaw += normalizeAngleDiff(targetYaw - ent.yaw) * Math.min(1.0, safeDt * 10.0);
      ent.body.rotation.y = ent.yaw;

      // 行走骨骼步态动画
      if (ent.limbs) {
        const activeSpeed = speed < 8.0 ? Math.min(speed, 2.2) : 0;
        if (activeSpeed > 0.08) {
          ent.walkPhase += safeDt * (4.5 + activeSpeed * 3.8);
        }
        const amp = THREE.MathUtils.clamp(activeSpeed * 0.42, 0.0, 0.58);
        const swing = Math.sin(ent.walkPhase) * amp;
        ent.limbs.legL.rotation.x = swing;
        ent.limbs.legR.rotation.x = -swing;
        ent.limbs.armL.rotation.x = -swing * 0.75;
        ent.limbs.armR.rotation.x = swing * 0.75;
      }
    }

    for (const [k, ent] of this._entities.entries()) {
      if (!activeKeys.has(k)) {
        if (nowMs - ent.lastSeenMs > 300) {
          ent.root.visible = false;
        }
      }
    }
  }

  dispose() {
    this._clearEntities();
  }
}
