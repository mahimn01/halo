import { Float32BufferAttribute, InstancedBufferAttribute, InstancedBufferGeometry } from 'three'
import measurements from '../data/layers.json'

// A lathed optical blank with a rolled outer edge and a polished bore. Draw all
// 34 slices together. The lathe profile is independent of the layer radii.
export function makePlates(segments = 168) {
  const profile: number[][] = []
  const corner = (r: number, y: number, angle: number) => {
    for (let i = 0; i < 5; i++) {
      const a = angle + (i * Math.PI) / 8
      profile.push([r + 0.015 * Math.cos(a), y + 0.31 * Math.sin(a), Math.cos(a), Math.sin(a)])
    }
  }
  corner(0.985, -0.69, -Math.PI / 2)
  corner(0.985, 0.69, 0)
  corner(0.015, 0.69, Math.PI / 2)
  corner(0.015, -0.69, Math.PI)
  profile.push(profile[0])
  const coords: number[] = []
  const normals: number[] = []
  const faces: number[] = []
  const stride = profile.length
  for (let j = 0; j <= segments; j++) {
    const a = (j / segments) * Math.PI * 2
    const x = Math.cos(a)
    const z = Math.sin(a)
    for (let i = 0; i < stride; i++) {
      const [r, y, nr, ny] = profile[i]
      coords.push(x * r, y, z * r)
      normals.push(x * nr, ny, z * nr)
      if (i === 0 || j === segments) continue
      const n = j * stride + i
      faces.push(n - 1, n, n + stride - 1, n + stride - 1, n, n + stride)
    }
  }
  const g = new InstancedBufferGeometry()
  g.setIndex(faces)
  g.setAttribute('position', new Float32BufferAttribute(coords, 3))
  g.setAttribute('normal', new Float32BufferAttribute(normals, 3))
  const values = measurements.layers.map(({ relative }) => relative)
  const lo = Math.min(...values)
  const range = Math.max(...values) - lo
  g.setAttribute('aLayer', new InstancedBufferAttribute(new Float32Array(values.map((_, i) => i)), 1))
  g.setAttribute('aChange', new InstancedBufferAttribute(new Float32Array(values.map(v => (v - lo) / range)), 1))
  g.instanceCount = values.length
  return g
}
