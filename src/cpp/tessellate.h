// SPDX-License-Identifier: Apache-2.0
//
// smlibpy's tessellation (tessellate.cpp): the kernel's grid, or halving for bodies with faces the
// grid leaves too coarse. Plain C++, shared by the Python extension and the JavaScript module.

#pragma once

#include <SmBrep.h>  // SmTessellationReport

#include <cstdint>
#include <string>
#include <vector>

class SmFace;
class SmPolyBrep;

namespace smlibpy {

struct TessellateOptions
{
    double chord_height_tolerance = 0.0;
    double curve_angle_tolerance_deg = 0.0;
    double surface_angle_tolerance_deg = 0.0;
    double max_edge_length = 0.0;
    double max_aspect_ratio = 0.0;
    std::string algorithm = "auto";  // auto, grid or halving
    bool allow_partial = false;
};

// The mesh (owned by the caller; null when the kernel failed), the kernel's status and report, and
// the algorithm used ("grid" or "halving").
struct Tessellation
{
    SmPolyBrep* mesh = nullptr;
    SmStatus status = SM_SUCCESS;
    SmTessellationReport report;
    std::string algorithm;
};

// Wrong options throw std::invalid_argument; a kernel failure is in the result's status.
Tessellation tessellate(SmBrep* brep, const TessellateOptions& options);
// "halving" if tessellate with algorithm "auto" halves the faces for these tolerances, else "grid".
std::string tessellation_algorithm(SmBrep* brep, double chord_height_tolerance, double surface_angle_tolerance_deg,
                                   double max_edge_length, double max_aspect_ratio);
// For each polygon of a mesh made of brep (the polygons with an outer loop of edges, in the mesh's
// order), the index of the face of brep it was made from, or -1.
std::vector<int32_t> poly_face_indices(SmPolyBrep* poly, SmBrep* brep);

// The estimated distance between the kernel's grid and a face twisted along a straight direction.
double grid_deviation(const SmFace* face, double chord_height_tolerance, double surface_angle_tolerance_deg,
                      double max_edge_length);

// Flat per-face triangle mesh produced directly via SM_PO_TRIANGLES without building SmPolyBrep.
struct FlatFaceMesh
{
    std::vector<double> vertices;    // 3 * numVerts
    std::vector<uint32_t> triangles; // 3 * numTris
    std::vector<float> normals;      // 9 * numTris (per-corner normals, matching Mesh.normals)
};

// Returns true and fills `out` (in brep->GetFaces() order) when the direct zero-PolyBrep fast path
// succeeded; returns false to fall back to tessellate() + _faceMeshes().
bool face_meshes_fast(SmBrep* brep, const TessellateOptions& options, std::vector<FlatFaceMesh>& out);

// Tessellates only the faces at `face_indices` (0-based into brep->GetFaces()) into `out` (in
// the same order as `face_indices`) by copying just those faces into a mini-BRep and running
// face_meshes_fast. Returns false if any index is invalid or tessellation fails.
bool face_meshes_subset(SmBrep* brep, const TessellateOptions& options,
                        const std::vector<uint32_t>& face_indices, std::vector<FlatFaceMesh>& out);

}  // namespace smlibpy
