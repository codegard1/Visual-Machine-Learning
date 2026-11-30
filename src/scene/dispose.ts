import * as THREE from 'three';

/**
 * Recursively releases GPU resources (geometries, materials, textures) held by
 * `root` and its descendants, then detaches it from its parent.
 */
export function disposeObject(root: THREE.Object3D): void {
  root.traverse((obj) => {
    const withGeometry = obj as Partial<THREE.Mesh>;
    withGeometry.geometry?.dispose();
    const material = (obj as Partial<THREE.Mesh>).material;
    if (material) {
      for (const m of Array.isArray(material) ? material : [material]) disposeMaterial(m);
    }
    if (obj instanceof THREE.InstancedMesh) obj.dispose();
  });
  root.removeFromParent();
}

function disposeMaterial(material: THREE.Material): void {
  for (const value of Object.values(material)) {
    if (value instanceof THREE.Texture) value.dispose();
  }
  material.dispose();
}
