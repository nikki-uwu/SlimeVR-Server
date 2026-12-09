import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls';

import { useEffect, useState, useRef, useLayoutEffect } from 'react';
import {
  BoneKind,
  createChildren,
  BasedSkeletonHelper,
} from '@/utils/skeletonHelper';
import {
  AmbientLight,
  Bone,
  BoxGeometry,
  BufferAttribute,
  BufferGeometry,
  DirectionalLight,
  EdgesGeometry,
  GridHelper,
  Group,
  LineBasicMaterial,
  LineSegments,
  Mesh,
  MeshBasicMaterial,
  MeshLambertMaterial,
  PerspectiveCamera,
  Quaternion,
  Scene,
  Vector2,
  Vector3,
  WebGLRenderer,
} from 'three';
import { BodyPart, BoneT } from 'solarxr-protocol';
import { QuaternionFromQuatT, isIdentity } from '@/maths/quaternion';
import classNames from 'classnames';
import { useLocalization } from '@fluent/react';
import { ErrorBoundary } from 'react-error-boundary';
import { Typography } from '@/components/commons/Typography';
import { useAtomValue } from 'jotai';
import { getLatestBonesFrame, subscribeBonesFrame } from '@/store/app-store';
import {
  isWindowHidden,
  subscribeWindowVisibility,
} from '@/utils/window-visibility';
import {
  showLearnedTrackersAtom,
  smartTrackingStatusAtom,
  TrackerVisualView,
  useSmartTrackingSubscription,
} from '@/hooks/smart-tracking';
import { Tween } from '@tweenjs/tween.js';
import { EyeIcon } from '@/components/commons/icon/EyeIcon';

const GROUND_COLOR = '#2c2c6b';

const MAX_TRACKER_SLOTS = 12;
const TRACKER_BODY_PART_MAP: Record<string, BodyPart> = {
  HIP: BodyPart.HIP,
  WAIST: BodyPart.WAIST,
  CHEST: BodyPart.CHEST,
  UPPER_CHEST: BodyPart.UPPER_CHEST,
  LEFT_UPPER_LEG: BodyPart.LEFT_UPPER_LEG,
  RIGHT_UPPER_LEG: BodyPart.RIGHT_UPPER_LEG,
  LEFT_LOWER_LEG: BodyPart.LEFT_LOWER_LEG,
  RIGHT_LOWER_LEG: BodyPart.RIGHT_LOWER_LEG,
  LEFT_UPPER_ARM: BodyPart.LEFT_UPPER_ARM,
  RIGHT_UPPER_ARM: BodyPart.RIGHT_UPPER_ARM,
};

// Just need to know the length of the total body, so don't need right legs
const Y_PARTS = [
  BodyPart.NECK,
  BodyPart.UPPER_CHEST,
  BodyPart.CHEST,
  BodyPart.WAIST,
  BodyPart.HIP,
  BodyPart.LEFT_UPPER_LEG,
  BodyPart.LEFT_LOWER_LEG,
];

export type SkeletonPreviewView = {
  left: number;
  bottom: number;
  width: number;
  height: number;
  camera: PerspectiveCamera;
  controls: OrbitControls;
  hidden: boolean;
  tween: Tween<Vector3>;
  onHeightChange: (view: SkeletonPreviewView, newHeight: number) => void;
};

function initializePreview(
  canvas: HTMLCanvasElement,
  skeleton: (BoneKind | Bone)[]
) {
  let lastRenderTimeRef = 0;
  let frameInterval = 1000 / TARGET_FRAMERATE;
  let renderingPaused = isWindowHidden();

  const views: SkeletonPreviewView[] = [];

  const resolution = new Vector2(canvas.clientWidth, canvas.clientHeight);
  const scene = new Scene();
  let renderer: WebGLRenderer | null = new WebGLRenderer({
    canvas,
    alpha: true,
    antialias: true,
  });
  renderer.setSize(canvas.clientWidth, canvas.clientHeight);

  const grid = new GridHelper(10, 50, GROUND_COLOR, GROUND_COLOR);
  grid.position.set(0, 0, 0);
  scene.add(grid);

  // Subtle lighting for 3D tracker box depth readability (does not affect unlit LineMaterial)
  const ambientLight = new AmbientLight(0xffffff, 0.78);
  scene.add(ambientLight);
  const dirLight = new DirectionalLight(0xffffff, 0.65);
  dirLight.position.set(2.5, 4.0, 3.0);
  scene.add(dirLight);

  const skeletonGroup = new Group();
  let skeletonHelper = new BasedSkeletonHelper(skeleton[0]);
  skeletonHelper.resolution.copy(resolution);
  skeletonGroup.add(skeletonHelper);

  // Shared geometries & materials for oriented 3D learned tracker boxes (zero per-frame alloc)
  // Slab shape: tallest vertically (+Y = 5.2 cm), medium width (+X = 3.6 cm), thin depth (+Z = 1.6 cm)
  const trackerOverlayGroup = new Group();
  const trackerBodyGeo = new BoxGeometry(0.036, 0.052, 0.016);
  const trackerFrontGeo = new BoxGeometry(0.024, 0.036, 0.003);
  const trackerEdgesGeo = new EdgesGeometry(trackerBodyGeo);

  const learnedBodyMat = new MeshLambertMaterial({ color: 0x183446 });
  const unlearnedBodyMat = new MeshLambertMaterial({ color: 0x334155 });
  const learnedFrontMat = new MeshBasicMaterial({ color: 0x50e897 });
  const unlearnedFrontMat = new MeshBasicMaterial({ color: 0x94a3b8 });
  const learnedEdgeMat = new LineBasicMaterial({ color: 0x50e897 });
  const unlearnedEdgeMat = new LineBasicMaterial({ color: 0x64748b });

  type TrackerSlot = {
    group: Group;
    bodyMesh: Mesh;
    frontMesh: Mesh;
    edges: LineSegments;
  };

  const trackerSlots: TrackerSlot[] = [];
  for (let i = 0; i < MAX_TRACKER_SLOTS; i++) {
    const group = new Group();
    group.visible = false;
    const bodyMesh = new Mesh(trackerBodyGeo, unlearnedBodyMat);
    const frontMesh = new Mesh(trackerFrontGeo, unlearnedFrontMat);
    frontMesh.position.set(0, 0, 0.0086); // +Z front-face orientation strip
    const edges = new LineSegments(trackerEdgesGeo, unlearnedEdgeMat);
    group.add(bodyMesh);
    group.add(frontMesh);
    group.add(edges);
    trackerOverlayGroup.add(group);
    trackerSlots.push({ group, bodyMesh, frontMesh, edges });
  }

  // Subtle tether lines from bone stick to each tracker box on skin
  const tetherPositions = new Float32Array(MAX_TRACKER_SLOTS * 2 * 3);
  const tetherGeo = new BufferGeometry();
  const tetherAttr = new BufferAttribute(tetherPositions, 3);
  tetherGeo.setAttribute('position', tetherAttr);
  tetherGeo.setDrawRange(0, 0);
  const tetherMat = new LineBasicMaterial({
    color: 0x50e897,
    transparent: true,
    opacity: 0.55,
  });
  const tetherLines = new LineSegments(tetherGeo, tetherMat);
  tetherLines.frustumCulled = false;
  trackerOverlayGroup.add(tetherLines);
  skeletonGroup.add(trackerOverlayGroup);

  // Reusable scratch math objects for 60 fps updates
  const _jointPos = new Vector3();
  const _offsetWorld = new Vector3();
  const _trackerPos = new Vector3();
  const _boneAnchor = new Vector3();
  const _boneQuat = new Quaternion();
  const _pcbQuat = new Quaternion();
  const _prevCamPos = new Vector3();
  const _prevCamQuat = new Quaternion();

  let latestBones: Map<BodyPart, BoneT> = new Map();
  let latestTrackerVisuals: TrackerVisualView[] = [];
  let showTrackersEnabled = true;

  const syncTrackerOverlays = () => {
    if (
      !showTrackersEnabled ||
      latestTrackerVisuals.length === 0 ||
      latestBones.size === 0
    ) {
      trackerOverlayGroup.visible = false;
      return;
    }
    trackerOverlayGroup.visible = true;

    const rootBone = latestBones.get(BoneKind.root);
    const rootX = rootBone?.headPositionG?.x ?? 0;
    const rootZ = rootBone?.headPositionG?.z ?? 0;

    let tetherVerts = 0;
    const count = Math.min(MAX_TRACKER_SLOTS, latestTrackerVisuals.length);
    for (let i = 0; i < MAX_TRACKER_SLOTS; i++) {
      const slot = trackerSlots[i];
      if (i >= count) {
        slot.group.visible = false;
        continue;
      }
      const tv = latestTrackerVisuals[i];
      const bp = TRACKER_BODY_PART_MAP[tv.bodyPart];
      const boneT = bp !== undefined ? latestBones.get(bp) : undefined;
      if (!tv.connected || !boneT || !boneT.headPositionG || !boneT.rotationG) {
        slot.group.visible = false;
        continue;
      }

      _jointPos.set(
        boneT.headPositionG.x - rootX,
        boneT.headPositionG.y,
        boneT.headPositionG.z - rootZ
      );
      _boneQuat
        .set(
          boneT.rotationG.x,
          boneT.rotationG.y,
          boneT.rotationG.z,
          boneT.rotationG.w
        )
        .normalize();

      const loc = tv.localOffsetMeters;
      _offsetWorld
        .set(loc[0] ?? 0, loc[1] ?? 0, loc[2] ?? 0)
        .applyQuaternion(_boneQuat);
      _trackerPos.copy(_jointPos).add(_offsetWorld);

      slot.group.position.copy(_trackerPos);
      if (tv.pcbLocalRot && tv.pcbLocalRot.length === 4) {
        _pcbQuat
          .set(
            tv.pcbLocalRot[0],
            tv.pcbLocalRot[1],
            tv.pcbLocalRot[2],
            tv.pcbLocalRot[3]
          )
          .normalize();
        slot.group.quaternion.copy(_boneQuat).multiply(_pcbQuat);
      } else {
        slot.group.quaternion.copy(_boneQuat);
      }
      slot.bodyMesh.material = tv.learned ? learnedBodyMat : unlearnedBodyMat;
      slot.frontMesh.material = tv.learned
        ? learnedFrontMat
        : unlearnedFrontMat;
      slot.edges.material = tv.learned ? learnedEdgeMat : unlearnedEdgeMat;
      slot.group.visible = true;

      // Perpendicular anchor point along the bone segment for crisp tether
      const tAlongBone = Math.max(
        0,
        Math.min(boneT.boneLength, -(loc[1] ?? 0))
      );
      _boneAnchor
        .set(0, -tAlongBone, 0)
        .applyQuaternion(_boneQuat)
        .add(_jointPos);

      const base = tetherVerts * 3;
      tetherPositions[base] = _boneAnchor.x;
      tetherPositions[base + 1] = _boneAnchor.y;
      tetherPositions[base + 2] = _boneAnchor.z;
      tetherPositions[base + 3] = _trackerPos.x;
      tetherPositions[base + 4] = _trackerPos.y;
      tetherPositions[base + 5] = _trackerPos.z;
      tetherVerts += 2;
    }

    tetherGeo.setDrawRange(0, tetherVerts);
    tetherAttr.needsUpdate = true;
  };

  scene.add(skeletonGroup);
  scene.add(skeleton[0]);

  let heightOffset = 0;
  let skeletonOffset = 0;

  const rebuildSkeleton = (
    newSkeleton: (BoneKind | Bone)[],
    bones: Map<BodyPart, BoneT>
  ) => {
    skeletonGroup.remove(skeletonHelper);
    skeletonHelper.dispose();
    scene.remove(skeleton[0]);

    skeleton = newSkeleton;

    skeletonHelper = new BasedSkeletonHelper(newSkeleton[0]);
    skeletonHelper.resolution.copy(resolution);
    skeletonGroup.add(skeletonHelper);
    scene.add(newSkeleton[0]);

    const hmd = bones.get(BodyPart.HEAD);
    const chest = bones.get(BodyPart.UPPER_CHEST);
    // Check if HMD is identity, if it's then use upper chest's rotation
    const quat = isIdentity(hmd?.rotationG)
      ? QuaternionFromQuatT(chest?.rotationG).normalize().invert()
      : QuaternionFromQuatT(hmd?.rotationG).normalize().invert();

    // Project quat to (0x, 1y, 0z)
    const VEC_Y = new Vector3(0, 1, 0);
    const vec = VEC_Y.multiplyScalar(
      new Vector3(quat.x, quat.y, quat.z).dot(VEC_Y) / VEC_Y.lengthSq()
    );
    const yawReset = new Quaternion(vec.x, vec.y, vec.z, quat.w).normalize();

    skeletonGroup.rotation.setFromQuaternion(yawReset);
    markDirty();
  };

  const computeUserHeight = (bones: Map<BodyPart, BoneT>) => {
    const hmd = bones.get(BodyPart.HEAD);
    if (hmd?.headPositionG?.y && hmd.headPositionG.y > 0) {
      return hmd.headPositionG.y / 0.936;
    }
    const yLength = Y_PARTS.map((x) => bones.get(x));
    if (yLength.some((x) => x === undefined)) return 0;
    return (
      (yLength as BoneT[]).reduce((prev, cur) => prev + cur.boneLength, 0) /
      0.936
    );
  };

  const computeSkeletonOffset = (bones: Map<BodyPart, BoneT>) => {
    const hmd = bones.get(BodyPart.HEAD);
    // If I know the head position, don't use an offset
    if (hmd?.headPositionG?.y !== undefined && hmd.headPositionG?.y > 0) {
      return 0;
    }
    const yLength = Y_PARTS.map((x) => bones.get(x));
    if (yLength.some((x) => x === undefined)) return 0;
    return (yLength as BoneT[]).reduce((prev, cur) => prev + cur.boneLength, 0);
  };

  const render = (delta: number): boolean => {
    let keepAnimating = false;
    views.forEach((v) => {
      if (!renderer) return;
      v.tween.update();
      if (v.hidden) return;
      _prevCamPos.copy(v.camera.position);
      _prevCamQuat.copy(v.camera.quaternion);
      v.controls.update(delta);
      if (
        v.camera.position.distanceToSquared(_prevCamPos) > 1e-10 ||
        Math.abs(v.camera.quaternion.dot(_prevCamQuat)) < 1 - 1e-8
      ) {
        keepAnimating = true;
      }

      const left = Math.floor(resolution.x * v.left);
      const bottom = Math.floor(resolution.y * v.bottom);
      const width = Math.floor(resolution.x * v.width);
      const height = Math.floor(resolution.y * v.height);
      if (width < 1 || height < 1) return;

      renderer.setViewport(left, bottom, width, height);
      renderer.setScissor(left, bottom, width, height);
      renderer.setScissorTest(true);

      v.camera.aspect = width / height;
      v.camera.updateProjectionMatrix();

      renderer.render(scene, v.camera);
    });
    return keepAnimating;
  };

  let animationFrameId: number | null = null;
  let throttleTimerId: ReturnType<typeof setTimeout> | null = null;
  let destroyed = false;
  let contextLost = false;
  let dirty = true;
  let activeTweens = 0;
  let controlsInteracting = false;
  const cleanupCallbacks: (() => void)[] = [];

  const cancelScheduledFrame = () => {
    if (animationFrameId !== null) {
      cancelAnimationFrame(animationFrameId);
      animationFrameId = null;
    }
    if (throttleTimerId !== null) {
      clearTimeout(throttleTimerId);
      throttleTimerId = null;
    }
  };

  const canRender = () =>
    !destroyed &&
    !contextLost &&
    !renderingPaused &&
    !isWindowHidden() &&
    resolution.x >= 2 &&
    resolution.y >= 2;

  const scheduleRender = () => {
    if (!canRender()) {
      cancelScheduledFrame();
      return;
    }
    if (!dirty && activeTweens === 0 && !controlsInteracting) return;
    if (animationFrameId !== null || throttleTimerId !== null) return;

    const now = performance.now();
    const elapsed = now - lastRenderTimeRef;
    if (elapsed >= frameInterval || frameInterval <= 20) {
      animationFrameId = requestAnimationFrame(animate);
    } else {
      const waitMs = Math.max(1, Math.ceil(frameInterval - elapsed));
      throttleTimerId = setTimeout(() => {
        throttleTimerId = null;
        if (
          canRender() &&
          (dirty || activeTweens > 0 || controlsInteracting) &&
          animationFrameId === null
        ) {
          animationFrameId = requestAnimationFrame(animate);
        }
      }, waitMs);
    }
  };

  const markDirty = () => {
    dirty = true;
    scheduleRender();
  };

  const animate = (currentTime: number) => {
    animationFrameId = null;
    if (!canRender()) return;

    const now = performance.now();
    const elapsed = now - lastRenderTimeRef;
    const minInterval =
      frameInterval <= 20 ? frameInterval - 1.5 : frameInterval;
    if (lastRenderTimeRef > 0 && elapsed < minInterval) {
      const remaining = frameInterval - elapsed;
      if (remaining > 8) {
        throttleTimerId = setTimeout(
          () => {
            throttleTimerId = null;
            scheduleRender();
          },
          Math.floor(remaining - 4)
        );
      } else {
        animationFrameId = requestAnimationFrame(animate);
      }
      return;
    }

    dirty = false;
    const keepAnimating = render(currentTime);
    lastRenderTimeRef =
      lastRenderTimeRef > 0 &&
      elapsed >= frameInterval &&
      elapsed <= frameInterval * 2
        ? now - (elapsed % frameInterval)
        : now;
    if (keepAnimating || dirty || activeTweens > 0 || controlsInteracting) {
      scheduleRender();
    }
  };

  const onContextLost = (event: Event) => {
    event.preventDefault();
    contextLost = true;
    cancelScheduledFrame();
  };
  const onContextRestored = () => {
    contextLost = false;
    skeletonHelper.markBonesDirty();
    tetherAttr.needsUpdate = true;
    lastRenderTimeRef = 0;
    markDirty();
  };
  canvas.addEventListener('webglcontextlost', onContextLost);
  canvas.addEventListener('webglcontextrestored', onContextRestored);

  scheduleRender();

  // Make sure orbit controls works only on the current view
  const onPointerMove = (event: PointerEvent) => {
    if (resolution.x < 1 || resolution.y < 1) return;
    const x = event.offsetX / resolution.x;
    const y = 1 - event.offsetY / resolution.y;
    views.forEach((v) => {
      if (
        x >= v.left &&
        x <= v.left + v.width &&
        y >= v.bottom &&
        y <= v.bottom + v.height
      ) {
        v.controls.enabled = true;
      } else {
        v.controls.enabled = false;
      }
    });
  };
  canvas.addEventListener('pointermove', onPointerMove);

  return {
    resize: (width: number, height: number) => {
      resolution.set(width, height);
      skeletonHelper.resolution.copy(resolution);
      if (renderer) {
        renderer.setSize(width, height);
      }
      if (width < 2 || height < 2) {
        cancelScheduledFrame();
      } else {
        markDirty();
      }
    },
    setFrameInterval: (interval: number) => {
      frameInterval = interval;
      if (throttleTimerId !== null) {
        clearTimeout(throttleTimerId);
        throttleTimerId = null;
        scheduleRender();
      }
    },
    setPaused: (paused: boolean) => {
      renderingPaused = paused;
      if (paused) {
        cancelScheduledFrame();
      } else {
        lastRenderTimeRef = 0;
        markDirty();
      }
    },
    rebuildSkeleton,
    updatesBones: (bones: Map<BodyPart, BoneT>) => {
      latestBones = bones;
      skeleton.forEach(
        (bone) => bone instanceof BoneKind && bone.updateData(bones)
      );
      skeletonHelper.markBonesDirty();
      const newHeight = computeUserHeight(bones);
      if (newHeight !== heightOffset) {
        heightOffset = newHeight;
        views.forEach((v) => {
          v.onHeightChange(v, heightOffset);
        });
      }

      const newSkeletinOffset = computeSkeletonOffset(bones);
      if (newSkeletinOffset != skeletonOffset) {
        skeletonOffset = newSkeletinOffset;
        skeletonGroup.position.set(0, skeletonOffset, 0);
      }

      syncTrackerOverlays();
      markDirty();
    },
    updateTrackerVisuals: (
      visuals: TrackerVisualView[],
      showTrackers: boolean
    ) => {
      latestTrackerVisuals = visuals;
      showTrackersEnabled = showTrackers;
      syncTrackerOverlays();
      markDirty();
    },
    destroy: () => {
      destroyed = true;
      cancelScheduledFrame();
      canvas.removeEventListener('pointermove', onPointerMove);
      canvas.removeEventListener('webglcontextlost', onContextLost);
      canvas.removeEventListener('webglcontextrestored', onContextRestored);
      cleanupCallbacks.forEach((fn) => fn());
      cleanupCallbacks.length = 0;
      views.forEach((v) => {
        v.tween.stop();
        v.controls.dispose();
      });
      grid.dispose();
      skeletonHelper.dispose();
      trackerBodyGeo.dispose();
      trackerFrontGeo.dispose();
      trackerEdgesGeo.dispose();
      tetherGeo.dispose();
      learnedBodyMat.dispose();
      unlearnedBodyMat.dispose();
      learnedFrontMat.dispose();
      unlearnedFrontMat.dispose();
      learnedEdgeMat.dispose();
      unlearnedEdgeMat.dispose();
      tetherMat.dispose();
      if (!renderer) return;
      renderer.dispose();
      renderer = null; // Very important for js to free the WebGL context. dispose does not to it alone
    },
    addView: ({
      left,
      bottom,
      width,
      height,
      position,
      hidden = false,
      onHeightChange,
    }: {
      left: number;
      bottom: number;
      width: number;
      height: number;
      position: Vector3;
      hidden?: boolean;
      onHeightChange: (view: SkeletonPreviewView, newHeight: number) => void;
    }) => {
      if (!renderer) return;

      const camera = new PerspectiveCamera(
        20,
        resolution.width / resolution.height,
        0.1,
        1000
      );

      const controls = new OrbitControls(camera, renderer.domElement);
      controls.maxDistance = 20;
      controls.dampingFactor = 0.2;
      controls.enableDamping = true;

      const onControlsChange = () => markDirty();
      const onControlsStart = () => {
        controlsInteracting = true;
        markDirty();
      };
      const onControlsEnd = () => {
        controlsInteracting = false;
        markDirty();
      };
      controls.addEventListener('change', onControlsChange);
      controls.addEventListener('start', onControlsStart);
      controls.addEventListener('end', onControlsEnd);
      cleanupCallbacks.push(() => {
        controls.removeEventListener('change', onControlsChange);
        controls.removeEventListener('start', onControlsStart);
        controls.removeEventListener('end', onControlsEnd);
      });

      const view: SkeletonPreviewView = {
        camera,
        left,
        bottom,
        width,
        height,
        controls,
        tween: undefined as unknown as Tween<Vector3>,
        hidden,
        onHeightChange,
      };

      let viewTweenRunning = false;
      const setTweenRunning = (running: boolean) => {
        if (viewTweenRunning === running) return;
        viewTweenRunning = running;
        activeTweens += running ? 1 : -1;
        if (running || !view.hidden) {
          markDirty();
        }
      };

      const tween = new Tween(position)
        .onUpdate(() => {
          camera.position.copy(position);
          if (!view.hidden) {
            markDirty();
          }
        })
        .onStart(() => setTweenRunning(true))
        .onComplete(() => setTweenRunning(false))
        .onStop(() => setTweenRunning(false));

      const origStart = tween.start.bind(tween);
      tween.start = ((time?: number, overrideStartingValues?: boolean) => {
        const res = origStart(time, overrideStartingValues);
        if (tween.isPlaying()) {
          setTweenRunning(true);
        }
        return res;
      }) as typeof tween.start;

      view.tween = tween;
      camera.position.copy(position);

      views.push(view);
      if (heightOffset !== 0) {
        view.onHeightChange(view, heightOffset);
      }
      markDirty();

      return view;
    },
  };
}

// SHARK: Smooth 60 FPS 3D skeleton preview when active (61 Hz threshold avoids
// 60 Hz vsync boundary frame skips), light 15 FPS when visible-but-unfocused
// (for VR overlays / 2nd monitor), and rAF stopped completely when document.hidden.
const TARGET_FRAMERATE = 61;
const BACKGROUND_FRAMERATE = 15;

type PreviewContext = ReturnType<typeof initializePreview>;

function SkeletonVisualizer({
  onInit,
  disabled = false,
  paused = false,
}: {
  onInit: (context: PreviewContext) => void;
  disabled?: boolean;
  paused?: boolean;
}) {
  const previewContext = useRef<PreviewContext | null>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const containerRef = useRef<HTMLDivElement>(null);
  const pausedRef = useRef(paused);
  pausedRef.current = paused;
  const syncActivityRef = useRef<(() => void) | null>(null);
  useSmartTrackingSubscription();
  const smartStatus = useAtomValue(smartTrackingStatusAtom);
  const showLearnedTrackers = useAtomValue(showLearnedTrackersAtom);
  const latestTrackerVisualsRef = useRef<TrackerVisualView[]>(
    smartStatus?.trackerVisuals ?? []
  );
  latestTrackerVisualsRef.current = smartStatus?.trackerVisuals ?? [];
  const showLearnedTrackersRef = useRef(showLearnedTrackers);
  showLearnedTrackersRef.current = showLearnedTrackers;

  useEffect(() => {
    syncActivityRef.current?.();
  }, [paused]);

  useEffect(() => {
    const context = previewContext.current;
    if (!context || disabled || paused || isWindowHidden()) return;
    context.updateTrackerVisuals(
      smartStatus?.trackerVisuals ?? [],
      showLearnedTrackers
    );
  }, [smartStatus?.trackerVisuals, showLearnedTrackers, disabled, paused]);

  useLayoutEffect(() => {
    if (disabled) return;
    const canvas = canvasRef.current;
    const container = containerRef.current;
    if (!canvas || !container) throw 'invalid state - no canvas or container';

    const boneMap = new Map<BodyPart, BoneT>();
    const fillBoneMap = (arr: BoneT[]) => {
      boneMap.clear();
      for (let i = 0; i < arr.length; i++) {
        boneMap.set(arr[i].bodyPart, arr[i]);
      }
    };
    let lastBoneCount = 0;

    const context = initializePreview(
      canvas,
      createChildren(boneMap, BoneKind.root)
    );
    previewContext.current = context;
    context.setFrameInterval(1000 / TARGET_FRAMERATE);

    const applyBones = (rawBones: BoneT[]) => {
      fillBoneMap(rawBones);
      if (boneMap.size === 0) return;
      if (boneMap.size !== lastBoneCount) {
        lastBoneCount = boneMap.size;
        context.rebuildSkeleton(
          createChildren(boneMap, BoneKind.root),
          boneMap
        );
      }
      context.updatesBones(boneMap);
    };

    const observer = new ResizeObserver(([e]) => {
      if (!e) return;
      context.resize(e.contentRect.width, e.contentRect.height);
    });
    observer.observe(container);

    const rect = container.getBoundingClientRect();
    context.resize(rect.width, rect.height);

    // Register caller camera views BEFORE syncing initial bones so height/yaw apply to views.
    onInit(context);

    let focused = document.hasFocus();
    let hovered = false;
    let wasPaused = true;
    const syncActivity = () => {
      if (isWindowHidden() || pausedRef.current) {
        hovered = false;
        wasPaused = true;
        context.setPaused(true);
        return;
      }
      context.setFrameInterval(
        1000 / (focused || hovered ? TARGET_FRAMERATE : BACKGROUND_FRAMERATE)
      );
      if (wasPaused) {
        wasPaused = false;
        const latest = getLatestBonesFrame();
        if (latest.length > 0) {
          applyBones(latest);
        }
        context.updateTrackerVisuals(
          latestTrackerVisualsRef.current,
          showLearnedTrackersRef.current
        );
      }
      context.setPaused(false);
    };
    syncActivityRef.current = syncActivity;
    syncActivity();

    const onEnter = () => {
      hovered = true;
      syncActivity();
    };
    const onLeave = () => {
      hovered = false;
      syncActivity();
    };
    const onFocus = () => {
      focused = true;
      syncActivity();
    };
    const onBlur = () => {
      focused = false;
      syncActivity();
    };
    const unsubVisibility = subscribeWindowVisibility(() => {
      syncActivity();
    });

    container.addEventListener('mouseenter', onEnter);
    container.addEventListener('mouseleave', onLeave);
    window.addEventListener('focus', onFocus);
    window.addEventListener('blur', onBlur);

    // Decoupled zero-React bones subscription: updates Three.js skeleton directly
    const unsubBones = subscribeBonesFrame((rawBones) => {
      if (isWindowHidden() || pausedRef.current) return;
      applyBones(rawBones);
    });

    return () => {
      syncActivityRef.current = null;
      unsubBones();
      unsubVisibility();
      observer.disconnect();
      context.destroy();
      previewContext.current = null;

      container.removeEventListener('mouseenter', onEnter);
      container.removeEventListener('mouseleave', onLeave);
      window.removeEventListener('focus', onFocus);
      window.removeEventListener('blur', onBlur);
    };
  }, [disabled]);

  return (
    <div ref={containerRef} className={classNames('w-full h-full')}>
      <canvas ref={canvasRef} className="w-full h-full" />
    </div>
  );
}

export function SkeletonVisualizerWidget({
  onInit = (context) => {
    context.addView({
      left: 0,
      bottom: 0,
      width: 1,
      height: 1,
      position: new Vector3(3, 2.5, -3),
      onHeightChange(v, newHeight) {
        v.controls.target.set(0, newHeight / 2, 0);
        const scale = Math.max(1, newHeight) / 1.5;
        v.camera.zoom = 1 / scale;
      },
    });
  },
  disabled = false,
  paused = false,
  toggleDisabled,
}: {
  onInit?: (context: PreviewContext) => void;
  disabled?: boolean;
  paused?: boolean;
  toggleDisabled?: () => void;
}) {
  const { l10n } = useLocalization();
  const [error, setError] = useState(false);

  return (
    <div className={classNames('w-full h-full relative')}>
      <div
        className={classNames('w-full h-full transition-all', {
          blur: disabled,
        })}
      >
        <ErrorBoundary onError={() => setError(true)} fallback={<></>}>
          <SkeletonVisualizer
            onInit={onInit}
            disabled={disabled}
            paused={paused}
          />
        </ErrorBoundary>
      </div>
      <div
        className={classNames(
          'absolute h-full w-full top-0 flex items-center justify-center transition-opacity duration-300',
          { 'opacity-0 pointer-events-none': !disabled || error }
        )}
      >
        <div
          className={classNames(
            'bg-background-90 rounded-lg p-2 px-3 flex gap-2 items-center',
            {
              'hover:bg-background-60 cursor-pointer': !!toggleDisabled,
              'cursor-not-allowed': !toggleDisabled,
            }
          )}
          onClick={() => toggleDisabled?.()}
        >
          <EyeIcon closed width={20} />
          <Typography id="preview-disabled_render" />
        </div>
      </div>
      <div
        className={classNames(
          'absolute h-full w-full top-0 flex items-center justify-center transition-opacity duration-300',
          { 'opacity-0 pointer-events-none': !error }
        )}
      >
        <div className="bg-background-90 rounded-lg p-2 px-3 flex gap-2 items-center">
          <Typography color="primary" textAlign="text-center">
            {l10n.getString('tips-failed_webgl')}
          </Typography>
        </div>
      </div>
    </div>
  );
}
