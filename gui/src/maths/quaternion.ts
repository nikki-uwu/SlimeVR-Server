import { Euler, Quaternion } from 'three';
import { QuatT } from 'solarxr-protocol';

export const rotationToQuatMap = {
  FRONT: new Quaternion(0, 1, 0, 0),
  FRONT_LEFT: new Quaternion(0, 0.924, 0, 0.383),
  LEFT: new Quaternion(0, 0.707, 0, 0.707),
  BACK_LEFT: new Quaternion(0, 0.383, 0, 0.924),
  FRONT_RIGHT: new Quaternion(0, -0.924, 0, 0.383),
  RIGHT: new Quaternion(0, -0.707, 0, 0.707),
  BACK_RIGHT: new Quaternion(0, -0.383, 0, 0.924),
  BACK: new Quaternion(0, 0, 0, 1),
};

export const MOUNTING_ROTATION_LABELS: ReadonlyArray<[Quaternion, string]> = [
  [rotationToQuatMap.BACK, 'tracker-rotation-back'],
  [rotationToQuatMap.FRONT, 'tracker-rotation-front'],
  [rotationToQuatMap.LEFT, 'tracker-rotation-left'],
  [rotationToQuatMap.RIGHT, 'tracker-rotation-right'],
  [rotationToQuatMap.BACK_LEFT, 'tracker-rotation-back_left'],
  [rotationToQuatMap.BACK_RIGHT, 'tracker-rotation-back_right'],
  [rotationToQuatMap.FRONT_LEFT, 'tracker-rotation-front_left'],
  [rotationToQuatMap.FRONT_RIGHT, 'tracker-rotation-front_right'],
];

export function getMountingRotationLabelKey(
  q?: QuatObject | Quaternion | null
): string {
  const curr = q instanceof Quaternion ? q : QuaternionFromQuatT(q);
  const match = MOUNTING_ROTATION_LABELS.find(([rot]) => similarQuaternions(rot, curr));
  return match ? match[1] : 'tracker-rotation-custom';
}

export type QuatObject = { x: number; y: number; z: number; w: number };

export function QuaternionFromQuatT(q?: QuatObject | null) {
  return q ? new Quaternion(q.x, q.y, q.z, q.w) : new Quaternion();
}

export function QuaternionToQuatT(q: QuatObject) {
  const quat = new QuatT();
  quat.x = q.x;
  quat.y = q.y;
  quat.z = q.z;
  quat.w = q.w;
  return quat;
}

export function MountingOrientationDegreesToQuatT(orientation: Quaternion) {
  return QuaternionToQuatT(orientation);
}

const RAD_TO_DEG = 180 / Math.PI;

export function getYawInDegrees(q?: QuatObject) {
  if (!q) return 0;

  //           X   Y    Z  Result
  // back:     0   0    0       0
  // front: -180 0.. -180     180
  // left:     0  90    0      90
  // right:    0 -90    0     -90

  const angles = new Euler().setFromQuaternion(QuaternionFromQuatT(q));
  return angles.y | 0
    ? Math.round(angles.y * RAD_TO_DEG)
    : Math.round(-angles.z * RAD_TO_DEG);
}

export function QuaternionToEulerDegrees(q?: QuatObject | null) {
  const angles = { x: 0, y: 0, z: 0 };
  if (!q) return angles;

  // When comparing tracker rotations, most important angle is yaw, so use YZX order which prioritizes yaw
  const a = new Euler().setFromQuaternion(new Quaternion(q.x, q.y, q.z, q.w), 'YZX');
  return { x: a.x * RAD_TO_DEG, y: a.y * RAD_TO_DEG, z: a.z * RAD_TO_DEG };
}

export function compareQuatT(a: QuatT | null, b: QuatT | null): boolean {
  if (!a || !b) return false;
  return a.w === b.w && a.x === b.x && a.y === b.y && a.z === b.z;
}

export function isIdentity(a?: QuatT | null): boolean {
  if (!a) return false;
  return a.w === 1 && a.x === 0 && a.y === 0 && a.z === 0;
}

export function similarQuaternions(
  a: Quaternion | null,
  b: Quaternion | null,
  tolerance = 1e-5
): boolean {
  if (!a || !b) return false;
  const sign = a.dot(b) < 0 ? -1 : 1;
  const dx = b.x * sign - a.x;
  const dy = b.y * sign - a.y;
  const dz = b.z * sign - a.z;
  const dw = b.w * sign - a.w;
  const len = dx * dx + dy * dy + dz * dz + dw * dw;
  const squareSum = a.lengthSq() + b.lengthSq();

  return len <= tolerance ** 2 * squareSum;
}
