# Copyright 2024 OceanCast Project.
# SCS regional grid-mesh connectivity.

from __future__ import annotations

import os

import numpy as np
import torch

from .icosahedral_mesh_pytorch import get_hierarchy_of_triangular_meshes_for_sphere


class GridMeshConnectivity:
    """Build a regional SCS graph instead of processing the full-sphere mesh.

    The dense model interface still accepts flattened [H*W] grid tensors, but the
    graph itself can keep only ocean grid nodes and the local mesh subgraph around
    South China Sea. Denoiser scatters the regional output back to dense grid order.
    """

    def __init__(
        self,
        mesh_size: int = 5,
        radius_ratio: float = 0.6,
        knn_chunk_size: int = 8192,
        cache_dir: str | None = None,
        cache_key: str | None = None,
        regional_mesh: bool = True,
        mesh_halo_rings: int = 2,
        use_ocean_grid: bool = True,
    ):
        self.mesh_size = int(mesh_size)
        self.radius_ratio = radius_ratio
        self.knn_chunk_size = int(knn_chunk_size)
        self.cache_dir = cache_dir
        self.cache_key = cache_key
        self.regional_mesh = bool(regional_mesh)
        self.mesh_halo_rings = int(mesh_halo_rings)
        self.use_ocean_grid = bool(use_ocean_grid)

    def _cache_path(self, lat_grid: np.ndarray, lon_grid: np.ndarray, grid_mask: np.ndarray | None) -> str | None:
        if not self.cache_dir:
            return None
        if lat_grid.ndim == 1 and lon_grid.ndim == 1:
            h, w = int(lat_grid.shape[0]), int(lon_grid.shape[0])
        else:
            h, w = int(lat_grid.shape[-2]), int(lat_grid.shape[-1])
        active = int(np.asarray(grid_mask).astype(bool).sum()) if grid_mask is not None and self.use_ocean_grid else h * w
        mode = "regional" if self.regional_mesh else "globalmesh"
        grid_mode = "ocean" if self.use_ocean_grid and grid_mask is not None else "dense"
        key = self.cache_key or f"scs_{mode}_{grid_mode}_mesh{self.mesh_size}_halo{self.mesh_halo_rings}_{h}x{w}_n{active}"
        return os.path.join(self.cache_dir, f"{key}.pt")

    def _chunked_topk(self, grid_xyz: torch.Tensor, mesh_verts: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
        values = []
        indices = []
        chunk = max(1, int(self.knn_chunk_size))
        k = min(int(k), int(mesh_verts.shape[0]))
        for start in range(0, grid_xyz.shape[0], chunk):
            stop = min(start + chunk, grid_xyz.shape[0])
            dists = torch.cdist(grid_xyz[start:stop], mesh_verts)
            vals, idx = torch.topk(dists, k=k, dim=1, largest=False)
            values.append(vals)
            indices.append(idx)
            del dists
        return torch.cat(values, dim=0), torch.cat(indices, dim=0)

    def latlon2xyz(self, lat, lon):
        lat_rad = np.deg2rad(lat)
        lon_rad = np.deg2rad(lon)
        x = np.cos(lat_rad) * np.cos(lon_rad)
        y = np.cos(lat_rad) * np.sin(lon_rad)
        z = np.sin(lat_rad)
        return np.stack([x, y, z], axis=-1)

    @staticmethod
    def _mesh_edges_from_faces(mesh_faces: torch.Tensor) -> torch.Tensor:
        e1 = torch.stack([mesh_faces[:, 0], mesh_faces[:, 1]], dim=0)
        e2 = torch.stack([mesh_faces[:, 1], mesh_faces[:, 2]], dim=0)
        e3 = torch.stack([mesh_faces[:, 2], mesh_faces[:, 0]], dim=0)
        m_edges_uni = torch.cat([e1, e2, e3], dim=1)
        m_edges_rev = torch.stack([m_edges_uni[1], m_edges_uni[0]], dim=0)
        return torch.unique(torch.cat([m_edges_uni, m_edges_rev], dim=1), dim=1)

    def _active_grid(
        self,
        lat_grid: np.ndarray,
        lon_grid: np.ndarray,
        grid_mask: np.ndarray | None,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        if lat_grid.ndim == 1 and lon_grid.ndim == 1:
            lat2d, lon2d = np.meshgrid(lat_grid, lon_grid, indexing="ij")
        else:
            lat2d, lon2d = lat_grid, lon_grid
        full_count = int(lat2d.size)
        if grid_mask is not None and self.use_ocean_grid:
            mask_flat = np.asarray(grid_mask).reshape(-1).astype(bool)
            if mask_flat.size != full_count:
                raise ValueError(f"grid_mask size {mask_flat.size} != grid size {full_count}")
            active_np = np.where(mask_flat)[0].astype(np.int64)
        else:
            active_np = np.arange(full_count, dtype=np.int64)
        if active_np.size == 0:
            raise ValueError("No active grid nodes for SCS graph")
        xyz_np = self.latlon2xyz(lat2d.reshape(-1)[active_np], lon2d.reshape(-1)[active_np])
        grid_xyz = torch.from_numpy(xyz_np).float().to(device)
        active_grid_indices = torch.from_numpy(active_np).long().to(device)
        full_shape = torch.tensor([int(lat2d.shape[0]), int(lat2d.shape[1])], dtype=torch.long, device=device)
        return grid_xyz, active_grid_indices, full_shape, full_count

    def _regional_mesh(
        self,
        grid_xyz: torch.Tensor,
        mesh_verts_global: torch.Tensor,
        m_edges_global: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        vals_seed, idx_seed = self._chunked_topk(grid_xyz, mesh_verts_global, k=4)
        del vals_seed
        active = torch.zeros(mesh_verts_global.shape[0], dtype=torch.bool, device=mesh_verts_global.device)
        active[idx_seed.reshape(-1)] = True
        src, dst = m_edges_global[0], m_edges_global[1]
        for _ in range(max(0, self.mesh_halo_rings)):
            expanded = active.clone()
            expanded[src[active[dst]]] = True
            expanded[dst[active[src]]] = True
            active = expanded
        selected_global = torch.nonzero(active, as_tuple=False).flatten()
        remap = torch.full((mesh_verts_global.shape[0],), -1, dtype=torch.long, device=mesh_verts_global.device)
        remap[selected_global] = torch.arange(selected_global.numel(), device=mesh_verts_global.device)
        keep_edges = active[m_edges_global[0]] & active[m_edges_global[1]]
        m_edges = remap[m_edges_global[:, keep_edges]]
        mesh_verts = mesh_verts_global[selected_global]
        return mesh_verts, m_edges

    def build_all(
        self,
        lat_grid: np.ndarray,
        lon_grid: np.ndarray,
        device: torch.device,
        grid_mask: np.ndarray | None = None,
    ):
        cache_path = self._cache_path(lat_grid, lon_grid, grid_mask)
        if cache_path and os.path.exists(cache_path):
            payload = torch.load(cache_path, map_location=device)
            return tuple(
                payload[name].to(device)
                for name in [
                    "gm_edges",
                    "m_edges",
                    "mg_edges",
                    "gm_feats",
                    "m_feats",
                    "mg_feats",
                    "mesh_pos",
                    "active_grid_indices",
                    "full_grid_shape",
                ]
            )

        grid_xyz, active_grid_indices, full_grid_shape, _ = self._active_grid(lat_grid, lon_grid, grid_mask, device)
        mesh_verts_global, mesh_faces = get_hierarchy_of_triangular_meshes_for_sphere(self.mesh_size)
        mesh_verts_global = mesh_verts_global.to(device)
        mesh_faces = mesh_faces.to(device)
        m_edges_global = self._mesh_edges_from_faces(mesh_faces)

        if self.regional_mesh:
            mesh_verts, m_edges = self._regional_mesh(grid_xyz, mesh_verts_global, m_edges_global)
        else:
            mesh_verts, m_edges = mesh_verts_global, m_edges_global

        k_gm = min(4, int(mesh_verts.shape[0]))
        vals, indices = self._chunked_topk(grid_xyz, mesh_verts, k=k_gm)
        senders_gm = torch.arange(grid_xyz.shape[0], device=device).unsqueeze(1).repeat(1, k_gm).flatten()
        receivers_gm = indices.flatten()
        gm_edges = torch.stack([senders_gm, receivers_gm], dim=0)
        diff_gm = mesh_verts[receivers_gm] - grid_xyz[senders_gm]
        gm_feats = torch.cat([diff_gm, vals.flatten().unsqueeze(1)], dim=1)

        senders_m = m_edges[0]
        receivers_m = m_edges[1]
        diff_m = mesh_verts[receivers_m] - mesh_verts[senders_m]
        m_feats = torch.cat([diff_m, torch.norm(diff_m, dim=1, keepdim=True)], dim=1)

        k_mg = min(3, int(mesh_verts.shape[0]))
        vals_mg, indices_mg = vals[:, :k_mg], indices[:, :k_mg]
        senders_mg = indices_mg.flatten()
        receivers_mg = torch.arange(grid_xyz.shape[0], device=device).unsqueeze(1).repeat(1, k_mg).flatten()
        mg_edges = torch.stack([senders_mg, receivers_mg], dim=0)
        diff_mg = grid_xyz[receivers_mg] - mesh_verts[senders_mg]
        mg_feats = torch.cat([diff_mg, vals_mg.flatten().unsqueeze(1)], dim=1)

        result = (
            gm_edges,
            m_edges,
            mg_edges,
            gm_feats,
            m_feats,
            mg_feats,
            mesh_verts,
            active_grid_indices,
            full_grid_shape,
        )
        if cache_path:
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            torch.save(
                {
                    "gm_edges": gm_edges.detach().cpu(),
                    "m_edges": m_edges.detach().cpu(),
                    "mg_edges": mg_edges.detach().cpu(),
                    "gm_feats": gm_feats.detach().cpu(),
                    "m_feats": m_feats.detach().cpu(),
                    "mg_feats": mg_feats.detach().cpu(),
                    "mesh_pos": mesh_verts.detach().cpu(),
                    "active_grid_indices": active_grid_indices.detach().cpu(),
                    "full_grid_shape": full_grid_shape.detach().cpu(),
                },
                cache_path,
            )
        return result
