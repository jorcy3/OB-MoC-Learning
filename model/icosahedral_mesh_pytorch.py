

# Copyright 2024 OceanCast Project.
# Icosahedral Mesh Generation (PyTorch)
# Generates spherical meshes via icosahedron subdivision.
# Fixed: Removed .item() call on integer indices in subdivide.

import torch
import numpy as np
from typing import Tuple, List


# Purpose: Handle the logic for get hierarchy of triangular meshes for sphere.
# Context: This function belongs to the OceanCast model stack or its supporting graph logic.
# Note: Keep file paths, tensor shapes, and side effects aligned with current callers.
# Contract: Inputs and outputs are defined by the signature below.

def get_hierarchy_of_triangular_meshes_for_sphere(splits: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Generates an icosahedral mesh with `splits` levels of subdivision.
    Returns:
        vertices: [V, 3] (x, y, z) on unit sphere
        faces: [F, 3] indices of vertices forming triangles
    """
    # Base Icosahedron (12 vertices, 20 faces)
    phi = (1 + np.sqrt(5)) / 2
    verts = [
        [-1,  phi, 0], [ 1,  phi, 0], [-1, -phi, 0], [ 1, -phi, 0],
        [ 0, -1,  phi], [ 0,  1,  phi], [ 0, -1, -phi], [ 0,  1, -phi],
        [ phi, 0, -1], [ phi, 0,  1], [-phi, 0, -1], [-phi, 0,  1]
    ]
    faces = [
        [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
        [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
        [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
        [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]
    ]
    
    verts = torch.tensor(verts, dtype=torch.float32)
    faces = torch.tensor(faces, dtype=torch.long)
    
    # Normalize to unit sphere
    verts = verts / torch.norm(verts, dim=1, keepdim=True)
    
    # Subdivision
    for _ in range(splits):
        verts, faces = subdivide(verts, faces)
        
    return verts, faces


# Purpose: Handle the logic for subdivide.
# Context: This function belongs to the OceanCast model stack or its supporting graph logic.
# Note: Keep file paths, tensor shapes, and side effects aligned with current callers.
# Contract: Inputs and outputs are defined by the signature below.

def subdivide(verts: torch.Tensor, faces: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Subdivides each triangle into 4 smaller triangles.
    """
    # We use a dictionary to track midpoints to ensure mesh connectivity (no duplicate vertices)
    midpoint_cache = {}
    new_verts = list(verts) # Keep existing vertices
    

    # Purpose: Handle the logic for get midpoint.
    # Context: This method belongs to subdivide and sits on the OceanCast model stack or its supporting graph logic.
    # Note: Keep state updates and shape assumptions aligned with the rest of the class.
    # Contract: Inputs and outputs are defined by the signature and surrounding object state.

    def get_midpoint(idx1, idx2):
        # [Fix] idx1 and idx2 are python ints from tolist(), no .item() needed
        key = tuple(sorted((idx1, idx2)))
        
        if key in midpoint_cache:
            return midpoint_cache[key]
        
        v1 = verts[idx1]
        v2 = verts[idx2]
        mid = (v1 + v2) * 0.5
        mid = mid / torch.norm(mid)
        
        new_idx = len(new_verts)
        new_verts.append(mid)
        midpoint_cache[key] = new_idx
        return new_idx

    new_faces = []
    # Convert faces to list for iteration
    faces_list = faces.tolist()
    
    for f in faces_list:
        v0, v1, v2 = f
        
        a = get_midpoint(v0, v1)
        b = get_midpoint(v1, v2)
        c = get_midpoint(v2, v0)
        
        # Create four child faces for each original face.
        new_faces.append([v0, a, c])
        new_faces.append([v1, b, a])
        new_faces.append([v2, c, b])
        new_faces.append([a, b, c])
        
    return torch.stack(new_verts), torch.tensor(new_faces, dtype=torch.long)
