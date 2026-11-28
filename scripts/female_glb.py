import struct, json, mmap
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

COMPONENTS = {5120:'i1',5121:'u1',5122:'<i2',5123:'<u2',5125:'<u4',5126:'<f4'}
SHAPES = {'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4}

class Glb:
    def __init__(self, path):
        with Path(path).open('rb') as file:
            self.data = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ)
        magic, version, total, length, chunk = struct.unpack_from('<4sIII4s', self.data)
        if (magic, version, total, chunk) != (b'glTF', 2, len(self.data), b'JSON'):
            raise ValueError(f'Invalid GLB: {path}')
        self.doc = json.loads(self.data[20:20+length]); self.bin_start = 28+length

    def array(self, index):
        accessor = self.doc['accessors'][index]
        view = self.doc['bufferViews'][accessor['bufferView']]
        dtype = np.dtype(COMPONENTS[accessor['componentType']])
        width = SHAPES[accessor['type']]
        offset = self.bin_start + view.get('byteOffset', 0) + accessor.get('byteOffset', 0)
        return np.ndarray((accessor['count'], width), dtype=dtype, buffer=self.data, offset=offset,
                          strides=(view.get('byteStride', dtype.itemsize * width), dtype.itemsize))

    def scene(self):
        def visit(index, parent, ancestors):
            node = self.doc['nodes'][index]
            name = node.get('name', str(index))
            transform = np.eye(4)
            if 'matrix' in node:
                transform = np.array(node['matrix']).reshape(4, 4).T
            else:
                transform[:3, :3] = Rotation.from_quat(node.get('rotation', [0,0,0,1])).as_matrix() * node.get('scale', [1,1,1])
                transform[:3, 3] = node.get('translation', [0,0,0])
            transform = parent @ transform
            path = ancestors + [(index, name)]
            yield node, path, transform
            for child in node.get('children', []):
                yield from visit(child, transform, path)
        for root in self.doc['scenes'][self.doc.get('scene', 0)]['nodes']:
            yield from visit(root, np.eye(4), [])

    def mesh(self, node, transform):
        parts = []; faces = []; count = 0
        for p in self.doc['meshes'][node['mesh']]['primitives']:
            if p.get('mode', 4) != 4:
                raise ValueError('Expected triangle primitives')
            points = self.array(p['attributes']['POSITION']) @ transform[:3,:3].T + transform[:3,3]
            triangles = self.array(p['indices']).reshape(-1, 3).astype('i4')
            if np.linalg.det(transform[:3,:3]) < 0:
                triangles = triangles[:, [0,2,1]]
            parts.append(points); faces.append(triangles+count); count += len(points)
        return np.concatenate(parts), np.concatenate(faces)

if __name__ == '__main__':
    import sys, re
    glb = Glb(sys.argv[1]); matches = re.compile(sys.argv[2], re.I)
    for node,path,transform in glb.scene():
        if 'mesh' in node and matches.search(path[-1][1]):
            v, f = glb.mesh(node, transform)
            print(path[-1], len(f), str(v.min(0).round(4)), str(v.max(0).round(4)), ' / '.join(x[1] for x in path[1:-1]))
