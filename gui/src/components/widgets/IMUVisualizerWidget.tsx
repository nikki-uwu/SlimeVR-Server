import { useEffect, useMemo, useRef, useState } from 'react';
import { TrackerDataT } from 'solarxr-protocol';
import { useTracker } from '@/hooks/tracker';
import { Typography } from '@/components/commons/Typography';
import { formatVector3 } from '@/utils/formatting';
import {
  AmbientLight,
  ArrowHelper,
  AxesHelper,
  Color,
  DoubleSide,
  Group,
  Material,
  Mesh,
  MeshBasicMaterial,
  Object3D,
  PerspectiveCamera,
  PlaneGeometry,
  Scene,
  SpotLight,
  Texture,
  Vector3,
  WebGLRenderer,
} from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader';
import { Button } from '@/components/commons/Button';
import { QuatObject } from '@/maths/quaternion';
import { useLocalization } from '@fluent/react';
import { Vector3Object } from '@/maths/vector3';
import { ErrorBoundary } from 'react-error-boundary';
import { StayAlignedInfo } from '@/components/stay-aligned/StayAlignedInfo';
import {
  isWindowHidden,
  subscribeWindowVisibility,
} from '@/utils/window-visibility';

const GROUND_COLOR = '#4444aa';
const MODEL_SCALE = 6.5;
const CANVAS_HEIGHT = 200;
const ACTIVE_FRAMERATE = 61;
const BACKGROUND_FRAMERATE = 15;

function disposeMaterial(material: Material) {
  for (const value of Object.values(material)) {
    if (value instanceof Texture) {
      value.dispose();
    }
  }
  material.dispose();
}

function disposeObject3D(root: Object3D) {
  root.traverse((obj) => {
    const meshLike = obj as {
      geometry?: { dispose?: () => void };
      material?: Material | Material[];
    };
    meshLike.geometry?.dispose?.();
    if (Array.isArray(meshLike.material)) {
      meshLike.material.forEach(disposeMaterial);
    } else if (meshLike.material) {
      disposeMaterial(meshLike.material);
    }
  });
}

// Three.js context - isolated from React
type IMUVisualizerContext = {
  scene: Scene;
  camera: PerspectiveCamera;
  renderer: WebGLRenderer;
  trackerGroup: Group;
  accelArrow: ArrowHelper;
  magArrow: ArrowHelper;
  update: (quat: QuatObject, vec: Vector3Object, mag: Vector3Object) => void;
  dispose: () => void;
};

async function initializeIMUVisualizer(
  canvas: HTMLCanvasElement,
  modelPath: string
): Promise<IMUVisualizerContext> {
  const scene = new Scene();

  const camera = new PerspectiveCamera(
    60,
    canvas.clientWidth / CANVAS_HEIGHT,
    0.1,
    1000
  );
  camera.position.set(0, 0, 7);

  const renderer = new WebGLRenderer({ canvas, alpha: true, antialias: true });
  renderer.setSize(canvas.clientWidth, CANVAS_HEIGHT);

  const ambientLight = new AmbientLight(0xffffff, 0.5 * Math.PI);
  scene.add(ambientLight);

  const spotLight = new SpotLight(0xffffff, 4000);
  spotLight.position.set(20, 20, 20);
  spotLight.angle = 0.09;
  spotLight.penumbra = 1;
  scene.add(spotLight);

  const trackerGroup = new Group();
  scene.add(trackerGroup);

  const loader = new GLTFLoader();
  let gltfScene: Object3D | null = null;
  try {
    const gltf = await loader.loadAsync(modelPath);
    gltfScene = gltf.scene;
  } catch (err) {
    renderer.dispose();
    scene.clear();
    throw err;
  }
  const modelGroup = new Group();
  modelGroup.scale.setScalar(MODEL_SCALE);
  modelGroup.rotation.x = Math.PI / 2;
  modelGroup.add(gltfScene);
  trackerGroup.add(modelGroup);

  const axesHelper = new AxesHelper(10);
  trackerGroup.add(axesHelper);

  const accelArrow = new ArrowHelper(
    new Vector3(0, 1, 0),
    new Vector3(0, 0, 0),
    1,
    0xffff00
  );
  scene.add(accelArrow);

  const magArrow = new ArrowHelper(
    new Vector3(0, 1, 0),
    new Vector3(0, 0, 0),
    1,
    Color.NAMES.aqua
  );
  scene.add(magArrow);

  const groundGeometry = new PlaneGeometry(50, 50, 10, 10);
  const groundMaterial = new MeshBasicMaterial({
    wireframe: true,
    color: GROUND_COLOR,
    transparent: true,
    opacity: 0.2,
    side: DoubleSide,
  });
  const ground = new Mesh(groundGeometry, groundMaterial);
  ground.position.set(0, -3, 0);
  ground.rotation.x = -Math.PI / 2;
  scene.add(ground);

  // Reusable scratch vectors to avoid per-packet allocations
  const _accelVec = new Vector3();
  const _magVec = new Vector3();
  const _magPos = new Vector3();

  let animationId: number | null = null;
  let throttleTimerId: ReturnType<typeof setTimeout> | null = null;
  let disposed = false;
  let contextLost = false;
  let dirty = true;
  let lastRenderTime = 0;
  let focused = typeof document !== 'undefined' ? document.hasFocus() : true;
  let hovered = false;
  let frameInterval =
    1000 / (focused || hovered ? ACTIVE_FRAMERATE : BACKGROUND_FRAMERATE);

  const cancelScheduled = () => {
    if (animationId !== null) {
      cancelAnimationFrame(animationId);
      animationId = null;
    }
    if (throttleTimerId !== null) {
      clearTimeout(throttleTimerId);
      throttleTimerId = null;
    }
  };

  const renderFrame = () => {
    animationId = null;
    if (disposed || contextLost || isWindowHidden()) return;
    const now = performance.now();
    const elapsed = now - lastRenderTime;
    const minInterval =
      frameInterval <= 20 ? frameInterval - 1.5 : frameInterval;
    if (lastRenderTime > 0 && elapsed < minInterval) {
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
        animationId = requestAnimationFrame(renderFrame);
      }
      return;
    }
    dirty = false;
    lastRenderTime =
      lastRenderTime > 0 &&
      elapsed >= frameInterval &&
      elapsed <= frameInterval * 2
        ? now - (elapsed % frameInterval)
        : now;
    renderer.render(scene, camera);
    if (dirty) {
      scheduleRender();
    }
  };

  const scheduleRender = () => {
    if (disposed || contextLost || isWindowHidden()) {
      cancelScheduled();
      return;
    }
    if (!dirty || animationId !== null || throttleTimerId !== null) return;
    const elapsed = performance.now() - lastRenderTime;
    if (elapsed >= frameInterval || frameInterval <= 20) {
      animationId = requestAnimationFrame(renderFrame);
    } else {
      const waitMs = Math.max(1, Math.ceil(frameInterval - elapsed));
      throttleTimerId = setTimeout(() => {
        throttleTimerId = null;
        if (
          !disposed &&
          !contextLost &&
          !isWindowHidden() &&
          dirty &&
          animationId === null
        ) {
          animationId = requestAnimationFrame(renderFrame);
        }
      }, waitMs);
    }
  };

  const syncActivity = () => {
    if (isWindowHidden()) {
      hovered = false;
      cancelScheduled();
      return;
    }
    frameInterval =
      1000 / (focused || hovered ? ACTIVE_FRAMERATE : BACKGROUND_FRAMERATE);
    if (throttleTimerId !== null) {
      clearTimeout(throttleTimerId);
      throttleTimerId = null;
    }
    dirty = true;
    scheduleRender();
  };

  const onFocus = () => {
    focused = true;
    syncActivity();
  };
  const onBlur = () => {
    focused = false;
    syncActivity();
  };
  const onEnter = () => {
    hovered = true;
    syncActivity();
  };
  const onLeave = () => {
    hovered = false;
    syncActivity();
  };
  const onContextLost = (event: Event) => {
    event.preventDefault();
    contextLost = true;
    cancelScheduled();
  };
  const onContextRestored = () => {
    contextLost = false;
    lastRenderTime = 0;
    dirty = true;
    scheduleRender();
  };

  const unsubVisibility = subscribeWindowVisibility(() => syncActivity());
  window.addEventListener('focus', onFocus);
  window.addEventListener('blur', onBlur);
  canvas.addEventListener('mouseenter', onEnter);
  canvas.addEventListener('mouseleave', onLeave);
  canvas.addEventListener('webglcontextlost', onContextLost);
  canvas.addEventListener('webglcontextrestored', onContextRestored);

  scheduleRender();

  const update = (quat: QuatObject, vec: Vector3Object, mag: Vector3Object) => {
    trackerGroup.quaternion.set(quat.x, quat.y, quat.z, quat.w);

    _accelVec.set(vec.x, vec.y, vec.z);
    const accelLength = _accelVec.length();
    if (accelLength > 0) {
      accelArrow.setDirection(_accelVec.divideScalar(accelLength));
      accelArrow.setLength(Math.sqrt(accelLength) * 2);
    }

    _magVec.set(mag.x, mag.y, mag.z);
    const magLen = _magVec.length();
    const magMag = Math.sqrt(magLen / 100);
    if (magLen > 0) {
      if (magArrow.parent === null) scene.add(magArrow);

      _magVec.divideScalar(magLen);
      _magPos.copy(_magVec).multiplyScalar(-magMag);
      magArrow.position.copy(_magPos);
      magArrow.setDirection(_magVec);
      magArrow.setLength(2 * magMag);
    } else {
      magArrow.removeFromParent();
    }

    dirty = true;
    scheduleRender();
  };

  const dispose = () => {
    disposed = true;
    cancelScheduled();
    unsubVisibility();
    window.removeEventListener('focus', onFocus);
    window.removeEventListener('blur', onBlur);
    canvas.removeEventListener('mouseenter', onEnter);
    canvas.removeEventListener('mouseleave', onLeave);
    canvas.removeEventListener('webglcontextlost', onContextLost);
    canvas.removeEventListener('webglcontextrestored', onContextRestored);
    if (gltfScene) {
      disposeObject3D(gltfScene);
      gltfScene = null;
    }
    axesHelper.dispose();
    accelArrow.dispose();
    magArrow.dispose();
    groundGeometry.dispose();
    groundMaterial.dispose();
    scene.clear();
    renderer.dispose();
  };

  return {
    scene,
    camera,
    renderer,
    trackerGroup,
    accelArrow,
    magArrow,
    update,
    dispose,
  };
}

function IMUVisualizerCanvas({
  quat,
  vec,
  mag,
  model,
}: {
  quat: QuatObject;
  vec: Vector3Object;
  mag: Vector3Object;
  model: string;
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const contextRef = useRef<IMUVisualizerContext | null>(null);
  const latestPropsRef = useRef({ quat, vec, mag });
  latestPropsRef.current = { quat, vec, mag };
  const [error, setError] = useState<Error | null>(null);

  useEffect(() => {
    if (!canvasRef.current) return;

    let mounted = true;

    initializeIMUVisualizer(canvasRef.current, model)
      .then((ctx) => {
        if (mounted) {
          contextRef.current = ctx;
          const latest = latestPropsRef.current;
          ctx.update(latest.quat, latest.vec, latest.mag);
        } else {
          ctx.dispose();
        }
      })
      .catch((err) => {
        if (mounted) {
          setError(err);
        }
      });

    return () => {
      mounted = false;
      contextRef.current?.dispose();
      contextRef.current = null;
    };
  }, [model]);

  useEffect(() => {
    contextRef.current?.update(quat, vec, mag);
  }, [quat, vec, mag]);

  if (error) {
    throw error;
  }

  return (
    <canvas
      ref={canvasRef}
      className="container"
      style={{
        width: '100%',
        height: CANVAS_HEIGHT,
        background: 'transparent',
      }}
    />
  );
}

export function IMUVisualizerWidget({ tracker }: { tracker: TrackerDataT }) {
  const { l10n } = useLocalization();
  const [enabled, setEnabled] = useState(false);
  const isExtension = useMemo(
    () => (tracker.trackerId?.trackerNum ?? 0) > 0,
    [tracker]
  );

  useEffect(() => {
    const state = localStorage.getItem('modelPreview');
    if (state) setEnabled(state === 'true');
  }, []);

  const { useRawRotationEulerDegrees, useIdentAdjRotationEulerDegrees } =
    useTracker(tracker);

  const rotationRaw = useRawRotationEulerDegrees();
  const rotationIdent = useIdentAdjRotationEulerDegrees() || rotationRaw;

  const quat = useMemo(
    () =>
      tracker?.rotationIdentityAdjusted ||
      tracker?.rotation || { x: 0, y: 0, z: 0, w: 1 },
    [tracker?.rotationIdentityAdjusted, tracker?.rotation]
  );

  const vec = useMemo(
    () =>
      tracker?.linearAcceleration ||
      tracker?.rawAcceleration || { x: 0, y: 0, z: 0 },
    [tracker?.linearAcceleration, tracker?.rawAcceleration]
  );

  const mag = useMemo(
    () => tracker?.rawMagneticVector || { x: 0, y: 0, z: 0 },
    [tracker?.rawMagneticVector]
  );

  const model = useMemo(
    () => (isExtension ? '/models/extension.gltf' : '/models/tracker.gltf'),
    [isExtension]
  );

  return (
    <div className="bg-background-70 flex flex-col p-3 rounded-lg gap-2">
      <Typography variant="section-title">
        {l10n.getString('widget-imu_visualizer')}
      </Typography>

      {tracker.position && (
        <div className="flex justify-between">
          <Typography>
            {l10n.getString('widget-imu_visualizer-position')}
          </Typography>
          <Typography>{formatVector3(tracker.position, 2)}</Typography>
        </div>
      )}

      <div className="flex justify-between">
        <Typography>
          {l10n.getString('widget-imu_visualizer-rotation_raw')}
        </Typography>
        <Typography>{formatVector3(rotationRaw, 2)}</Typography>
      </div>

      <div className="flex justify-between">
        <Typography>
          {l10n.getString('widget-imu_visualizer-rotation_preview')}
        </Typography>
        <Typography>{formatVector3(rotationIdent, 2)}</Typography>
      </div>

      {tracker.linearAcceleration && (
        <div className="flex justify-between">
          <Typography>
            {l10n.getString('widget-imu_visualizer-acceleration')}
          </Typography>
          <Typography>
            {formatVector3(tracker.linearAcceleration, 1)}
          </Typography>
        </div>
      )}

      {tracker.rawMagneticVector && (
        <div className="flex justify-between">
          <Typography>
            {l10n.getString('tracker-infos-magnetometer')}
          </Typography>
          <Typography>{formatVector3(tracker.rawMagneticVector, 1)}</Typography>
        </div>
      )}

      {!!tracker.stayAligned && (
        <div className="flex justify-between">
          <Typography>
            {l10n.getString('widget-imu_visualizer-stay_aligned')}
          </Typography>
          <StayAlignedInfo color="primary" tracker={tracker} />
        </div>
      )}

      {!enabled && (
        <Button
          variant="secondary"
          onClick={() => {
            setEnabled(true);
            localStorage.setItem('modelPreview', 'true');
          }}
        >
          {l10n.getString('widget-imu_visualizer-preview')}
        </Button>
      )}
      {enabled && (
        <>
          <Button
            variant="secondary"
            onClick={() => {
              setEnabled(false);
              localStorage.setItem('modelPreview', 'false');
            }}
          >
            {l10n.getString('widget-imu_visualizer-hide')}
          </Button>
          <ErrorBoundary
            fallback={
              <Typography color="primary" textAlign="text-center">
                {l10n.getString('tips-failed_webgl')}
              </Typography>
            }
          >
            <IMUVisualizerCanvas
              quat={quat}
              vec={vec}
              mag={mag}
              model={model}
            />
          </ErrorBoundary>
        </>
      )}
    </div>
  );
}
