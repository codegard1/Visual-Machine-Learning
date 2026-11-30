import * as THREE from 'three';
import type { VisualizationPayload } from '../telemetry/types';
import type { VisualizationScene } from './types';

export interface CollectedGpuResources {
  readonly geometries: Set<THREE.BufferGeometry>;
  readonly materials: Set<THREE.Material>;
  readonly textures: Set<THREE.Texture>;
}

export interface DisposalTracker {
  readonly resources: CollectedGpuResources;
  assertAllDisposed(): void;
}

/** Collects all unique Three.js geometries, materials, and textures under `root`. */
export function collectGpuResources(root: THREE.Object3D): CollectedGpuResources {
  const geometries = new Set<THREE.BufferGeometry>();
  const materials = new Set<THREE.Material>();
  const textures = new Set<THREE.Texture>();

  root.traverse((obj) => {
    const geom = (obj as Partial<THREE.Mesh>).geometry;
    if (geom instanceof THREE.BufferGeometry) {
      geometries.add(geom);
    }

    const mat = (obj as Partial<THREE.Mesh>).material;
    if (mat) {
      const list = Array.isArray(mat) ? mat : [mat];
      for (const m of list) {
        materials.add(m);
        for (const value of Object.values(m)) {
          if (value instanceof THREE.Texture) {
            textures.add(value);
          }
        }
      }
    }
  });

  return { geometries, materials, textures };
}

/**
 * Wraps `.dispose()` on every collected GPU resource under `root` and returns
 * a tracker whose `assertAllDisposed()` fails with exact leaked counts if any
 * resource was missed.
 */
export function trackDisposals(root: THREE.Object3D): DisposalTracker {
  const resources = collectGpuResources(root);
  const disposedGeometries = new Set<THREE.BufferGeometry>();
  const disposedMaterials = new Set<THREE.Material>();
  const disposedTextures = new Set<THREE.Texture>();

  for (const geom of resources.geometries) {
    const orig = geom.dispose.bind(geom);
    geom.dispose = () => {
      disposedGeometries.add(geom);
      orig();
    };
  }

  for (const mat of resources.materials) {
    const orig = mat.dispose.bind(mat);
    mat.dispose = () => {
      disposedMaterials.add(mat);
      orig();
    };
  }

  for (const tex of resources.textures) {
    const orig = tex.dispose.bind(tex);
    tex.dispose = () => {
      disposedTextures.add(tex);
      orig();
    };
  }

  return {
    resources,
    assertAllDisposed() {
      const leakedGeometries = resources.geometries.size - disposedGeometries.size;
      const leakedMaterials = resources.materials.size - disposedMaterials.size;
      const leakedTextures = resources.textures.size - disposedTextures.size;

      if (leakedGeometries > 0 || leakedMaterials > 0 || leakedTextures > 0) {
        throw new Error(
          `Undisposed GPU resources detected: geometries=${leakedGeometries}/${resources.geometries.size}, materials=${leakedMaterials}/${resources.materials.size}, textures=${leakedTextures}/${resources.textures.size}`,
        );
      }
    },
  };
}

/** Asserts every transform, BufferAttribute, and InstancedMesh matrix under `root` is finite. */
export function assertFiniteGeometry(root: THREE.Object3D): void {
  root.traverse((obj) => {
    const label = obj.name || obj.type;
    for (const v of [obj.position.x, obj.position.y, obj.position.z]) {
      if (!Number.isFinite(v)) throw new Error(`Non-finite position on ${label}`);
    }
    for (const v of [
      obj.quaternion.x,
      obj.quaternion.y,
      obj.quaternion.z,
      obj.quaternion.w,
      obj.rotation.x,
      obj.rotation.y,
      obj.rotation.z,
    ]) {
      if (!Number.isFinite(v)) throw new Error(`Non-finite rotation on ${label}`);
    }
    for (const v of [obj.scale.x, obj.scale.y, obj.scale.z]) {
      if (!Number.isFinite(v)) throw new Error(`Non-finite scale on ${label}`);
    }

    const geom = (obj as Partial<THREE.Mesh>).geometry;
    if (geom instanceof THREE.BufferGeometry) {
      for (const [attrName, attr] of Object.entries(geom.attributes)) {
        const arr = attr.array as ArrayLike<number>;
        for (let i = 0; i < arr.length; i++) {
          if (!Number.isFinite(arr[i])) {
            throw new Error(`Non-finite BufferAttribute "${attrName}" at index ${i} on ${label}`);
          }
        }
      }
    }

    if (obj instanceof THREE.InstancedMesh) {
      const matArr = obj.instanceMatrix.array as ArrayLike<number>;
      for (let i = 0; i < obj.count * 16; i++) {
        if (!Number.isFinite(matArr[i])) {
          throw new Error(`Non-finite instanceMatrix at index ${i} on ${label}`);
        }
      }
      if (obj.instanceColor) {
        const colArr = obj.instanceColor.array as ArrayLike<number>;
        for (let i = 0; i < obj.count * 3; i++) {
          if (!Number.isFinite(colArr[i])) {
            throw new Error(`Non-finite instanceColor at index ${i} on ${label}`);
          }
        }
      }
    }
  });
}

/**
 * Headlessly exercises a `VisualizationScene` lifecycle:
 * construct -> attach to parent -> apply payloads -> update frames ->
 * verify finite buffers -> dispose -> verify 100% GPU disposal & detachment.
 */
export function assertSceneLifecycle<TPayload extends VisualizationPayload>(
  factory: () => VisualizationScene<NoInfer<TPayload>>,
  payloads: readonly TPayload[],
): void {
  const parent = new THREE.Group();
  const scene = factory();
  parent.add(scene.root);
  const tracker = trackDisposals(scene.root);

  for (const payload of payloads) {
    scene.apply(payload);
    scene.update(1 / 60);
    scene.update(1 / 60);
    assertFiniteGeometry(scene.root);
  }

  scene.clearTransient?.();
  scene.dispose();
  tracker.assertAllDisposed();
  if (scene.root.parent !== null) {
    throw new Error('Scene root was not detached from parent on dispose()');
  }
}
