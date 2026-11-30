// SPDX-License-Identifier: Apache-2.0
//
// Tessellation that chooses how the faces of a body are divided (`smlibpy._core.ext`):
//
//   tessellate(brep, ...)               sm.tessellate (SmApiTessellate) with the choice below
//   tessellation_algorithm(brep, ...)   "grid" or "halving" for the given tolerances
//   grid_deviation(face, ...)                how far the facets of the grid would be off a face
//
//   (and in tessellate: the grid of a free-form face checked against its surface at its control
//   points, see grid_misses_surface; edges of surfaces of revolution split onto the surface where
//   their middle is off by more than the chord height, see split_far_edges)
//
// The kernel's tessellator (SmTess) knows two ways to divide a B-spline face (any other surface
// is approximated by Bezier patches, which are always halved):
//
//   * SM_TA_FASTER_TESSELLATION, the grid. It is the SmTess default, SmBrep::ConvertToPolyBrep
//     (and so SmApiTessellate) never changes it and SmBrep::OutputGraphics hard-codes it. A face
//     is halved until the control polygon of each part turns by less than 30 degrees both ways
//     (SmSurfaceCache::m_dStartFastSubdivisionAngleDeg), then each part is cut into a grid in one
//     go (SmSurfaceCache::SubdivideByBlock). The grid lines are where the curves of constant
//     parameter along the four borders of the part need points for the chord height and the
//     angle tolerance (SmSurface::FindTessellationSplits). The blocks between the lines are never
//     tested against the chord height; only if all four borders of the part are straight are the
//     lines placed by its diagonals instead (bCheckDiagonals).
//   * SM_TA_FEWER_POLYGONS, the halving: the parts are halved until each one is flat within the
//     chord height and turns by less than the angle tolerance (TestAgainstTolerances).
//
// A face which is straight in one direction and twisted along it (the sides of a twisted bar, a
// ruled loft between different curves, the walls of a thickened free-form sheet) has straight
// borders in that direction, so its grid has no lines across it: a facet reaches from one side
// of the face to the other, and its two triangles are off the face by about width / 4 * the
// angle the straight lines turn by from one grid line to the next. No parameter prevents it: the
// max aspect ratio is not applied to a grid, and the max edge length divides every face of the
// body in both directions.
//
// So tessellate() estimates for each face how far the facets of the grid would be off
// (grid_deviation) and divides a body with a face beyond twice the chord height by halving. The
// choice is per body: SmTess::Phase1SetupBrep builds the subdivision of every face with the
// algorithm of the tessellator, and the edges are split to match it, so there is no mixing them
// without changing the kernel. A body without such a face is tessellated by SmApiTessellate as
// before, with the same facets. The halving costs more facets (a twisted face needs them in
// proportion to 1 / chord height, the other curved faces of such a body get more than the grid
// would give them) and time. Two things it needs here:
//
//   * no max edge length and no max aspect ratio: the halving with either divides faces down to
//     the smallest part it allows (a thousandth of the face each way: 0.26 to 1.6 million facets
//     and seconds for a box or a cylinder). A body is never halved when one is asked for.
//   * trim curves inside the surface's domain: SmTess::SplitFaceEdgesToUVSize splits an edge as
//     long as it is longer than the parts it borders, which CheckAgainstSurfaceCache finds by
//     their domains without a tolerance. The trim curves of a box lie 1e-14 outside the domain of
//     their faces, so such an edge finds no part and stays whole, and a fan of long triangles
//     reaches from its ends to the halved parts next to it (2.9 times the chord height off on a
//     twisted plate). The copy that is halved gets its trim curves moved onto the border.

#include "kernel.h"
#include "tessellate.h"

#include <SmApiBrep.h>
#include <SmApiQueries.h>
#include <SmApiTessellationParams.h>
#include <SmBSplineSurface.h>
#include <SmCopyBrepMap.h>
#include <SmGraphicsExtern.h>
#include <SmSurfaceCache.h>
#include <SmTess.h>
#include <SmTopologyTraverser.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "../../third_party/patches/SMLib/src/kernos_earcut.hpp"

namespace
{

constexpr double kPi = 3.14159265358979323846;

// The grid is given up if its facets are estimated to be off a face by more than this multiple
// of the chord height. The estimate assumes the largest steps the tolerances allow; the steps of
// the tessellator are usually between half of that and that. So above a factor of 2 the facets
// of the grid are off by more than the chord height, below it by less than twice the chord
// height, which is what the grid gives other curved faces as well.
constexpr double kMaxDeviationFactor = 2.0;

// The tessellator takes a border of a part for straight if it stays within a tenth of the chord
// height of its chord (FindTessellationSplits). A surface whose curves of constant parameter stay
// within this fraction of the chord height is taken for one with straight borders only.
constexpr double kMaxStraightFactor = 0.01;

// A direction of a face is checked for being straight at curves of constant parameter at these
// fractions of the extent of the face, and each curve at the points at these fractions of its
// length. The first two points are the ends of the curve. The middle curve comes first: this is
// where most faces turn out not to be straight.
constexpr double kCurveFractions[] = {0.5, 0.0, 1.0, 0.25, 0.75};
constexpr double kPointFractions[] = {0.0, 1.0, 0.5, 0.25, 0.75};
constexpr int kFractions = 5;

// Positions along a straight face at which its twist is measured.
constexpr int kTwistSamples = 16;

// A length, a speed or a bend below this is zero.
constexpr double kZero = 1.0e-12;

// Trim curve control points at most this far outside the domain of their surface (relative to
// the size of the domain) are moved onto its border before halving.
constexpr double kTrimSnap = 1.0e-9;

// Only a B-spline surface is cut into a grid. Of these, a plane, a cone or cylinder and an
// extruded curve are straight but cannot be twisted, a sphere and a torus are not straight.
bool can_be_twisted(const SmSurface* surface)
{
    return surface->IsKindOf(SmBSplineSurface_TYPE) && !surface->IsKindOf(SmPlane_TYPE)
           && !surface->IsKindOf(SmCone_TYPE) && !surface->IsKindOf(SmSphere_TYPE)
           && !surface->IsKindOf(SmTorus_TYPE) && !surface->IsKindOf(SmSurfOfExtrusion_TYPE);
}

// The parameters at the given fractions of the domain; `fraction` runs along `direction`.
SmPoint2d parameters_at(const SmExtent2d& domain, SmSurfParamType direction, double fraction, double other)
{
    return direction == SM_SP_U ? domain.Evaluate(fraction, other) : domain.Evaluate(other, fraction);
}

// The grid divides a face along a direction only where a curve of constant parameter needs a
// point. A curve which does not leave its chord by more than the chord height and does not turn
// by more than the angle tolerance needs none. True if the curves along `direction` are straight
// in that sense.
bool is_straight(const SmSurface* surface, const SmExtent2d& domain, SmSurfParamType direction, double chord_height,
                 double angle_tol)
{
    for (double curve : kCurveFractions)
    {
        SmPoint3d points[kFractions];
        for (int i = 0; i < kFractions; ++i)
        {
            if (surface->EvaluatePoint(parameters_at(domain, direction, kPointFractions[i], curve), points[i]) != SM_SUCCESS)
                return false;
            if (i < 2)
                continue;
            const SmVector3d chord = points[1] - points[0];
            const SmVector3d offset = points[i] - points[0];
            const double length = chord.Length();
            // a curve which returns to its start is closed, unless all its points are the same (a pole)
            const double sag = length < kZero ? offset.Length() : (chord * offset).Length() / length;
            if (sag > chord_height)
                return false;
            // an arc of this height turns by 8 * height / length
            if (angle_tol > 0.0 && length >= kZero && 8.0 * sag > angle_tol * length)
                return false;
        }
    }
    return true;
}

// The grid of a part whose four borders are straight is placed by the two diagonals of the part,
// which bend with its twist (bCheckDiagonals in SubdivideByBlock, for plain B-spline surfaces).
// So the grid is right for a surface which is straight in both directions: a ruled surface
// between two straight lines which are not in a plane. The whole surface has to be straight, not
// only the part of the face: a part can be cut out of either of them.
bool is_divided_by_diagonals(const SmSurface* surface, double chord_height)
{
    if (surface->GetType() != SmBSplineSurface_TYPE)
        return false;
    const SmExtent2d domain = surface->GetNaturalUVDomain();
    const double tolerance = kMaxStraightFactor * chord_height;
    return is_straight(surface, domain, SM_SP_U, tolerance, 0.0) && is_straight(surface, domain, SM_SP_V, tolerance, 0.0);
}

// The largest step of the parameter of a curve (with these first and second derivatives) the
// tolerances allow: its chord stays within the chord height and is not longer than the max edge
// length, and its tangent does not turn by more than the angle tolerance. `limit` if nothing
// limits it.
double largest_step(const SmVector3d& first, const SmVector3d& second, double chord_height, double angle_tol,
                    double max_edge_length, double limit)
{
    const double speed = first.Length();
    if (speed < kZero)
        return limit;
    double step = limit;
    if (max_edge_length > 0.0)
        step = std::min(step, max_edge_length / speed);
    const SmVector3d tangent = first * (1.0 / speed);
    // a step h leaves its chord by bend * h^2 / 8 and turns by bend * h / speed
    const double bend = (second - tangent * second.Dot(tangent)).Length();
    if (bend >= kZero)
    {
        step = std::min(step, std::sqrt(8.0 * chord_height / bend));
        if (angle_tol > 0.0)
            step = std::min(step, angle_tol * speed / bend);
    }
    return step;
}

// A facet of the grid of a face which is straight along `direction` has two of the straight
// lines as sides. With the ends A and B of a line, which move by A' and B' per unit of the
// parameter along the face, the lines turn out of the plane of the facet by
// |det(A', B - A, B')| / |(B - A) x (A' + B')| per unit. The two triangles of a facet are off the
// face by a quarter of what its corners are out of a plane, that is by half of this times the
// step between two grid lines.
double twist_deviation(const SmSurface* surface, const SmExtent2d& domain, SmSurfParamType direction,
                       double chord_height, double angle_tol, double max_edge_length)
{
    const bool along_u = direction == SM_SP_U;
    const double extent = along_u ? domain.GetVInterval().GetLength() : domain.GetUInterval().GetLength();
    double deviation = 0.0;
    for (int sample = 0; sample < kTwistSamples; ++sample)
    {
        const double along = (sample + 0.5) / kTwistSamples;
        // point, first and second derivative across the lines, at both ends of a line
        SmVector3d ends[2][3];
        bool valid = true;
        for (int side = 0; side < 2 && valid; ++side)
        {
            const SmPoint2d uv = parameters_at(domain, direction, side, along);
            // in the order D, Dv, Dvv or D, Du, Duu
            valid = surface->Evaluate(uv, along_u ? 0 : 2, along_u ? 2 : 0, side == 0, side == 0, FALSE, ends[side],
                                      FALSE)
                    == SM_SUCCESS;
        }
        if (!valid)
            continue;
        const SmVector3d line = ends[1][0] - ends[0][0];
        const double out = (line * (ends[0][1] + ends[1][1])).Length();
        if (out < kZero)
            continue;
        const double twist = std::fabs(ends[0][1].Dot(line * ends[1][1])) / (2.0 * out);
        // the grid divides the face along its length as its two borders demand, and a line only
        // by the max edge length
        const double step = std::min(largest_step(ends[0][1], ends[0][2], chord_height, angle_tol, max_edge_length, extent),
                                     largest_step(ends[1][1], ends[1][2], chord_height, angle_tol, max_edge_length, extent));
        const double parts = max_edge_length > 0.0 ? std::ceil(line.Length() / max_edge_length) : 1.0;
        deviation = std::max(deviation, twist * step / std::max(parts, 1.0));
    }
    return deviation;
}

// How far the facets of the grid are estimated to be off a face because it is twisted along a
// direction in which it is straight. 0 for a face which is not straight in either direction (the
// grid divides it both ways), for a straight face which is not twisted (a plane, a cylinder, a
// cone) and for a face of a surface which is straight in both directions (divided by its
// diagonals). `angle_tol_deg` is the angle tolerance of the faces: the one of the edges adds
// points to the borders of a face but no lines to its grid, and those points do not help where
// the two borders of a face are divided differently.
double face_grid_deviation(const SmFace* face, double chord_height, double angle_tol_deg, double max_edge_length)
{
    const SmSurface* surface = face ? face->GetSurface() : nullptr;
    if (!surface || !(chord_height > 0.0) || !can_be_twisted(surface))
        return 0.0;
    const SmExtent2d domain = face->GetUVDomain();
    const double angle_tol = angle_tol_deg > 0.0 ? angle_tol_deg * kPi / 180.0 : 0.0;
    const SmSurfParamType directions[] = {SM_SP_U, SM_SP_V};
    bool straight[2];
    for (int i = 0; i < 2; ++i)
        straight[i] = is_straight(surface, domain, directions[i], chord_height, angle_tol);
    if ((!straight[0] && !straight[1]) || is_divided_by_diagonals(surface, chord_height))
        return 0.0;
    double deviation = 0.0;
    for (int i = 0; i < 2; ++i)
        if (straight[i])
            deviation = std::max(deviation, twist_deviation(surface, domain, directions[i], chord_height, angle_tol,
                                                             max_edge_length > 0.0 ? max_edge_length : 0.0));
    return deviation;
}

// The halving for a body with a face whose grid would be off by more than twice the chord
// height, the grid otherwise. Without a chord height a face is divided by its angles only, which
// a twisted face does not show, so the grid is kept; with a max edge length or a max aspect ratio
// as well (the halving cannot take them, see the top).
SmTessAlgorithmType choose_algorithm(const SmBrep* brep, double chord_height, double surface_angle_tol_deg,
                                     double max_edge_length, double max_aspect_ratio)
{
    if (!brep || !(chord_height > 0.0) || max_edge_length != 0.0 || max_aspect_ratio != 0.0)
        return SM_TA_FASTER_TESSELLATION;
    SmTArray<SmFace*> faces;
    brep->GetFaces(faces);
    for (ULONG i = 0; i < faces.GetSize(); ++i)
        if (face_grid_deviation(faces[i], chord_height, surface_angle_tol_deg, 0.0) > kMaxDeviationFactor * chord_height)
            return SM_TA_FEWER_POLYGONS;
    return SM_TA_FASTER_TESSELLATION;
}

// Moves the control points of trim curves which lie a hair outside the domain of the B-spline
// surface of their face onto its border (see the top), so that the tessellator splits the edges
// along the border of the domain to the size of the parts next to them.
void move_trims_into_domains(SmBrep* brep)
{
    SmTArray<SmFace*> faces;
    brep->GetFaces(faces);
    for (ULONG f = 0; f < faces.GetSize(); ++f)
    {
        const SmSurface* surface = faces[f]->GetSurface();
        SmFaceuse* faceuse = faces[f]->GetUpwardFaceuse();
        if (!surface || !faceuse || !surface->IsKindOf(SmBSplineSurface_TYPE))
            continue;
        const SmExtent2d domain = surface->GetNaturalUVDomain();
        const SmPoint2d lo = domain.GetMin(), hi = domain.GetMax();
        const double snap = kTrimSnap * std::max(1.0, domain.GetSize().Length());
        SmTArray<SmEdgeuse*> edgeuses;
        faceuse->GetEdgeuses(edgeuses);
        for (ULONG i = 0; i < edgeuses.GetSize(); ++i)
        {
            SmBSplineCurve* trim = edgeuses[i]->GetUVTrimCurve();
            SmTArray<SmPoint3d> poles;
            SmTArray<double> weights;
            if (!trim || trim->GetControlPolygon(poles, weights) != SM_SUCCESS)
                continue;
            const bool rational = weights.GetSize() == poles.GetSize();
            for (ULONG k = 0; k < poles.GetSize(); ++k)
            {
                SmPoint3d pole = poles[k];
                const double u = std::min(std::max(pole.x, lo.x), hi.x);
                const double v = std::min(std::max(pole.y, lo.y), hi.y);
                if ((u == pole.x && v == pole.y) || std::fabs(u - pole.x) > snap || std::fabs(v - pole.y) > snap)
                    continue;
                pole.x = u;
                pole.y = v;
                trim->SetControlPoint(rational ? SM_CP_EUCLIDIAN_RATIONAL : SM_CP_NON_RATIONAL, k, pole,
                                      rational ? weights[k] : 1.0);
            }
        }
    }
}

// SmBrep::ConvertToPolyBrep (as SmApiTessellate calls it) with the halving: the same copy of the
// body, failure records, report, output, faces and back pointers; the kernel function always
// uses the grid.
SmStatus convert_by_halving(SmBrep* brep, SmPolyBrep*& result, double chord_height, double curve_angle_tol_deg,
                            double surface_angle_tol_deg, SmTArray<SmTessellationFailure>* failures,
                            SmTessellationReport* report)
{
    result = nullptr;
    if (report)
    {
        *report = SmTessellationReport();
        SmTArray<SmEdge*> edges;
        brep->GetEdges(edges);
        report->inputManifold = !edges.IsEmpty();
        for (SmEdge* edge : edges)
            if (!edge->IsManifold())
                report->inputManifold = FALSE;
    }
    if (report && !failures)
        failures = &report->failures;
    if (failures)
        failures->SetSize(0);

    const SmContext& context = *brep->GetContext();
    SmTemporaryChangeValue<SmBoolean> doing_boolean(SM_CONST_CAST(SmContext*, &context)->GetDoingBooleanRef(), TRUE);

    SmCurveTessDriver curve_driver(0, chord_height, curve_angle_tol_deg, 0.0, 0.0001, FALSE);
    SmSurfaceTessDriver surface_driver(chord_height, surface_angle_tol_deg, 0.0, 0.0, 0.001, 0.0);
    SmTess tess(context, curve_driver, surface_driver);
    tess.SetAdvancingFront(FALSE);
    tess.SetTessellationAlgorithm(SM_TA_FEWER_POLYGONS);

    // The tessellator splits the edges of the body it works on: it gets a copy, which it owns
    // from Phase1SetupBrep on and deletes with itself.
    SmCopyBrepMap copy_map;
    SmBrep* copy = new (context) SmBrep(*brep, &copy_map);
    move_trims_into_domains(copy);

    SmTArray<SmFace*> original_faces, copy_faces;
    brep->GetFaces(original_faces);
    copy->GetFaces(copy_faces);
    // failures name the faces by their index in the original body
    std::unordered_map<SmFace*, ULONG> source_index;
    if (failures)
    {
        std::unordered_map<SmFace*, ULONG> original_index;
        for (ULONG i = 0; i < original_faces.GetSize(); ++i)
            original_index.emplace(original_faces[i], i);
        if (original_faces.GetSize() != copy_faces.GetSize())
        {
            delete copy;
            return SM_ERR;
        }
        for (SmFace* face : copy_faces)
        {
            const auto found = original_index.find((SmFace*)copy_map.GetAt(face));
            if (found == original_index.end())
            {
                delete copy;
                return SM_ERR;
            }
            source_index.emplace(face, found->second);
            original_index.erase(found);
        }
    }
    auto record = [&](SmFace* face, SmTessellationStage stage, SmStatus status) -> SmStatus {
        if (!failures)
            return SM_SUCCESS;
        const auto found = source_index.find(face);
        if (found == source_index.end())
            return SM_ERR;
        for (const auto& failure : *failures)
            if (failure.lFaceIndex == found->second)
                return SM_SUCCESS;
        failures->Add({found->second, stage, status});
        if (report && failures != &report->failures)
            report->failures.Add({found->second, stage, status});
        return SM_SUCCESS;
    };

    // Phase 1: the edges of all faces, and the subdivision of every face
    SmBoolean some_failed = FALSE;
    SmTArray<SmStatus> boundary_status;
    SmTArray<SmFace*> failed_boundaries;
    const SmStatus setup = tess.Phase1SetupBrep(copy, some_failed, nullptr, &boundary_status);
    for (ULONG i = 0; i < boundary_status.GetSize(); ++i)
        if (boundary_status[i] != SM_SUCCESS)
        {
            failed_boundaries.Add(copy_faces[i]);
            SER(record(copy_faces[i], SM_TS_BOUNDARY_PREPARATION, boundary_status[i]));
        }
    SER(setup);

    copy->GetFaces(copy_faces);
    SmPolygonOutputCallback output;
    output.SetOutputType(SM_PO_CREATE_POLYBREP);

    if (copy_faces.GetSize() > 0)
    {
        // the facets of the faces which are connected to each other end up in one shell
        SmNewMarkAndLock mark_lock((SmContext*)copy_faces[0]->GetContext());
        const SmMarkType mark = mark_lock.GetMarkType();
        SmTopologyTraverser traverser;
        SmTArray<SmFace*> connected;
        for (ULONG i = 0; i < copy_faces.GetSize(); ++i)
        {
            SmFace* face = copy_faces[i];
#ifdef SM_INDEXING
            face->SetUserIndex1(i);
#endif
            if (face->IsMarked(mark))
                continue;
            traverser.CollectFaces(face, connected, mark);
            SmPolyShell* shell = nullptr;
            for (ULONG j = 0; j < connected.GetSize(); ++j)
            {
                if (failed_boundaries.IsIn(connected[j]))
                    continue;
                // Phase 2: the facets of the face
                SmStatus status = tess.Phase2CreateFacePolygons(connected[j]);
                if (status != SM_SUCCESS)
                {
                    SER(record(connected[j], SM_TS_FACE_TESSELLATION, status));
                    continue;
                }
                if ((status = tess.OutputFacePolygons(connected[j], output, &shell)) != SM_SUCCESS)
                {
                    SER(record(connected[j], SM_TS_POLYGON_OUTPUT, status));
                    // the output may be modified already; the tessellator discards it
                    return status;
                }
                // Phase 3: the temporary data of the face
                tess.Phase3DeleteFacePolygons(connected[j]);
            }
        }
    }
    SER(output.CompletedPolygonOutput());

    SmPolyBrep* poly = tess.Get3DPolyBrep();
    if (!poly)
        return SM_SUCCESS;  // no faces to output
    // otherwise the tessellator deletes the facets with itself
    tess.Set3DPolyBrep(nullptr);

#ifdef SM_INDEXING
    // The facets refer to the faces of the copy. They have to refer to the faces of the body
    // (and get their attributes, as SmApiTessellate asks); smlibpy reads their surfaces.
    SmTArray<SmPolyFace*> poly_faces;
    poly->GetPolyFaces(poly_faces);
    SmFace *last_copy = nullptr, *original = nullptr;
    for (ULONG i = 0; i < poly_faces.GetSize(); ++i)
    {
        SmFace* copy_face = poly_faces[i]->GetOriginalFace();
        if (copy_face != last_copy)
        {
            original = (SmFace*)copy_map.GetAt(copy_face);
            last_copy = copy_face;
        }
        poly_faces[i]->SetOriginalFace(original, TRUE);
    }
    // A vertex lists the faces it has a normal for: facets up to here, faces of the body after.
    SmTArray<SmPolyVertex*> poly_vertices;
    poly->GetPolyVertices(poly_vertices);
    for (ULONG i = 0; i < poly_vertices.GetSize(); ++i)
    {
        SmTArray<SmTopology*>& vertex_faces = poly_vertices[i]->GetFacesRef();
        for (ULONG j = 0; j < vertex_faces.GetSize(); ++j)
        {
            SmPolyFace* poly_face = SM_CAST_PTR(SmPolyFace, vertex_faces[j]);
            if (poly_face)
                vertex_faces[j] = poly_face->GetOriginalFace();
        }
    }
#endif
    // the copy the tessellator worked on is deleted with it
    poly->SetOKBackPtrs(FALSE);
    result = poly;

    if (report)
    {
        ULONG lamina = 0, spine = 0;
        SmTArray<SmPolyEdge*> edges;
        poly->GetPolyEdges(edges);
        for (SmPolyEdge* edge : edges)
        {
            if (edge->IsLamina())
                ++lamina;
            else if (edge->IsSpine())
                ++spine;
        }
        report->hasMesh = TRUE;
        report->laminaEdges = lamina;
        report->spineEdges = spine;
        report->outputManifold = !edges.IsEmpty() && lamina == 0 && spine == 0;
    }
    return SM_SUCCESS;
}

// SmApiTessellate with the halving: the same rules for partial output and failures.
SmStatus tessellate_by_halving(SmBrep* brep, SmPolyBrep*& result, const SmTessellationParams& params,
                               bool allow_partial, SmTessellationReport& report)
{
    SmTArray<SmTessellationFailure> failures;
    const SmStatus status = convert_by_halving(brep, result, params.dChordHeightTol, params.dCurveAngleTolDeg,
                                               params.dSurfaceAngleTolDeg, &failures, &report);
    if (status != SM_SUCCESS || (!failures.IsEmpty() && !allow_partial) || result == nullptr)
    {
        if (result)
        {
            result->SetOKBackPtrs(FALSE);
            delete result;
            result = nullptr;
        }
        if (status != SM_SUCCESS)
            return status;
        SER_MSG(SM_ERR, _T("Tessellation failed to produce a complete mesh"));
    }
    return SM_SUCCESS;
}

const char* algorithm_name(SmTessAlgorithmType algorithm)
{
    return algorithm == SM_TA_FEWER_POLYGONS ? "halving" : "grid";
}

// The normal a facet corner has for a face of the body (the vertex lists one per face it is on).
bool corner_normal(SmPolyVertex* vertex, const SmFace* face, SmVector3d& normal)
{
    const auto& faces = vertex->GetFacesRef();
    const auto& normals = vertex->GetNormalsRef();
    for (ULONG i = 0; i < faces.GetSize() && i < normals.GetSize(); ++i)
        if (faces[i] == static_cast<const SmTopology*>(face))
            return normal = normals[i], true;
    return false;
}

// The point of a face's surface nearest to p, and the surface normal there.
bool onto_surface(const SmFace* face, const SmPoint3d& p, SmPoint3d& q, SmVector3d& normal)
{
    const SmSurface* surface = face->GetSurface();
    SmSolutionArray solutions;
    if (surface->GlobalPointSolve(face->GetUVDomain(), SM_SO_MINIMIZE, p, SmTol::GetZoneTol3d(face), nullptr,
                                  SM_SR_SINGLE, solutions) != SM_SUCCESS || solutions.GetSize() < 1)
        return false;
    const SmPoint2d uv(solutions[0].m_vStart[0], solutions[0].m_vStart[1]);
    return surface->EvaluatePoint(uv, q) == SM_SUCCESS && surface->EvaluateNormal(uv, TRUE, TRUE, normal) == SM_SUCCESS;
}

// The distance from p to the triangle abc.
double to_triangle(const SmPoint3d& p, const SmPoint3d& a, const SmPoint3d& b, const SmPoint3d& c)
{
    // the closest point by the regions of the triangle (Ericson, Real-Time Collision Detection 5.1.5)
    const SmVector3d ab = b - a, ac = c - a, ap = p - a;
    const double d1 = ab.Dot(ap), d2 = ac.Dot(ap);
    if (d1 <= 0 && d2 <= 0)
        return p.DistanceBetween(a);
    const SmVector3d bp = p - b;
    const double d3 = ab.Dot(bp), d4 = ac.Dot(bp);
    if (d3 >= 0 && d4 <= d3)
        return p.DistanceBetween(b);
    const double vc = d1 * d4 - d3 * d2;
    if (vc <= 0 && d1 >= 0 && d3 <= 0)
        return p.DistanceBetween(a + ab * (d1 / (d1 - d3)));
    const SmVector3d cp = p - c;
    const double d5 = ab.Dot(cp), d6 = ac.Dot(cp);
    if (d6 >= 0 && d5 <= d6)
        return p.DistanceBetween(c);
    const double vb = d5 * d2 - d1 * d6;
    if (vb <= 0 && d2 >= 0 && d6 <= 0)
        return p.DistanceBetween(a + ac * (d2 / (d2 - d6)));
    const double va = d3 * d6 - d5 * d4;
    if (va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0)
        return p.DistanceBetween(b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6))));
    const double denominator = 1.0 / (va + vb + vc);
    return p.DistanceBetween(a + ab * (vb * denominator) + ac * (vc * denominator));
}

// Whether the grid's facets of a free-form face (a B-spline surface that can be twisted, see
// can_be_twisted) miss its surface by more than twice the chord height. The grid places its lines
// by the curves along the borders of the face, so a bump inside a face with straight borders falls
// between them: an interpolated 21 x 21 sheet with one point raised by 5 was meshed flat (its
// highest corner at 0.16 for a chord height of 0.01). The surface is tested at the Greville points
// of its control net, where each control point pulls it most (up to 64 of them each way), against
// the facets of its face.
bool grid_misses_surface(SmPolyBrep* poly, double chord_height)
{
    SmTArray<SmPolyFace*> poly_faces;
    poly->GetPolyFaces(poly_faces);
    std::unordered_map<const SmFace*, std::vector<SmPoint3d>> corners;  // three per facet
    for (ULONG i = 0; i < poly_faces.GetSize(); ++i)
    {
        const SmFace* face = poly_faces[i]->GetOriginalFace();
        SmPolyLoop* loop = poly_faces[i]->GetOuterPolyLoop();
        if (!face || !loop || !can_be_twisted(face->GetSurface()))
            continue;
        SmTArray<SmPolyEdge*> edges;
        loop->GetPolyEdges(edges);
        auto& list = corners[face];
        for (ULONG k = 1; k + 1 < edges.GetSize(); ++k)  // (a fan from the first corner)
            list.insert(list.end(), {edges[0]->GetStartPoint(), edges[k]->GetStartPoint(), edges[k + 1]->GetStartPoint()});
    }
    for (const auto& [face, list] : corners)
    {
        const auto* surface = static_cast<const SmBSplineSurface*>(face->GetSurface());
        const ULONG nu = surface->GetNumberControlPoints(SM_SP_U), nv = surface->GetNumberControlPoints(SM_SP_V);
        const ULONG su = std::max<ULONG>(1, (nu + 63) / 64), sv = std::max<ULONG>(1, (nv + 63) / 64);
        for (ULONG iu = 0; iu < nu; iu += su)
            for (ULONG iv = 0; iv < nv; iv += sv)
            {
                const SmPoint2d uv(surface->GetGrevilleAbscissa(SM_SP_U, iu), surface->GetGrevilleAbscissa(SM_SP_V, iv));
                int where = SM_PC_UNKNOWN;
                SmPoint3d p;
                if (SmApiFaceClassifyUV(face, uv, where) != SM_SUCCESS || where != SM_PC_FACE ||
                    surface->EvaluatePoint(uv, p) != SM_SUCCESS)
                    continue;
                double nearest = std::numeric_limits<double>::infinity();
                for (size_t k = 0; k + 2 < list.size() && nearest > 2.0 * chord_height; k += 3)
                    nearest = std::min(nearest, to_triangle(p, list[k], list[k + 1], list[k + 2]));
                if (nearest > 2.0 * chord_height)
                    return true;
            }
    }
    return false;
}

// The corner of a triangle facet opposite its edge `edge`: the edge that starts there.
SmPolyEdge* opposite(SmPolyEdge* edge)
{
    return edge->GetCCWPolyEdge() ? edge->GetCCWPolyEdge()->GetCCWPolyEdge() : nullptr;
}

// The kernel's facets of a surface of revolution can be far off it: the grid puts a fan of long
// slivers along the seam near both poles of a sphere, 0.68 off for a chord height of 0.01 (68
// times). Here an edge inside such a face (both its facets on that face) whose middle lies further
// than the chord height from the surface is split there, on the surface, and the two triangles
// beside it become four, until no such edge is left: the mesh stays closed, and the new corner gets
// the surface normal. An edge is tested only where its length and the angle between its corner
// normals say it may bend off by more than half the chord height (a circle of the radius they give
// bends off its chord by length * angle / 8). Free-form faces are not split (a bump between the
// grid's lines leaves no trace in the normals; see grid_misses_surface), nor polygons that are not
// triangles.
void split_far_edges(SmPolyBrep* poly, double chord_height)
{
    if (!poly || !(chord_height > 0.0))
        return;
    for (int pass = 0; pass < 24; ++pass)
    {
        struct Split
        {
            SmPolyEdge* edge;
            const SmFace* face;
            SmPoint3d point;
            SmVector3d normal;
            double off;
        };
        std::vector<Split> splits;
        SmTArray<SmPolyEdge*> edges;
        poly->GetPolyEdges(edges);
        for (ULONG i = 0; i < edges.GetSize(); ++i)
        {
            SmPolyEdge* edge = edges[i];
            SmPolyEdge* mate = edge->GetRadial();
            if (!mate || mate == edge || mate->GetRadial() != edge || edge > mate)
                continue;  // (not between two facets, or seen from the other side)
            SmPolyFace* f1 = edge->GetPolyFace();
            SmPolyFace* f2 = mate->GetPolyFace();
            const SmFace* face = f1 ? f1->GetOriginalFace() : nullptr;
            if (!face || !f2 || f2->GetOriginalFace() != face || !face->GetSurface()->IsKindOf(SmSurfOfRevolution_TYPE))
                continue;
            if (opposite(edge) == nullptr || opposite(edge)->GetCCWPolyEdge() != edge || opposite(mate) == nullptr ||
                opposite(mate)->GetCCWPolyEdge() != mate)
                continue;  // (not two triangles)
            SmVector3d na, nb;
            SmPolyVertex* a = edge->GetStartPolyVertex();
            SmPolyVertex* b = edge->GetEndPolyVertex();
            if (!corner_normal(a, face, na) || !corner_normal(b, face, nb))
                continue;
            double angle = 0.0;
            na.AngleBetween(nb, angle);
            const double length = edge->GetLength();
            if (!(length * angle / 8.0 > 0.5 * chord_height))
                continue;
            const SmPoint3d middle = (a->GetPoint() + b->GetPoint()) * 0.5;
            SmPoint3d q;
            SmVector3d n;
            if (!onto_surface(face, middle, q, n))
                continue;
            const double off = q.DistanceBetween(middle);
            if (!(off > chord_height))
                continue;
            if (n.Dot(na + nb) < 0)
                n = -n;  // (the face's side)
            splits.push_back({edge, face, q, n, off});
        }
        if (splits.empty())
            return;
        std::sort(splits.begin(), splits.end(), [](const Split& x, const Split& y) { return x.off > y.off; });
        std::unordered_set<const SmPolyFace*> changed;
        for (const Split& s : splits)
        {
            SmPolyEdge* mate = s.edge->GetRadial();
            SmPolyFace* f1 = s.edge->GetPolyFace();
            SmPolyFace* f2 = mate->GetPolyFace();
            if (changed.count(f1) || changed.count(f2))
                continue;  // (split in this pass already: tested again in the next)
            SmPolyEdge* far1 = opposite(s.edge);  // the edges that start at the corners across
            SmPolyEdge* far2 = opposite(mate);
            SmPolyEdge* added = nullptr;
            SmPolyVertex* corner = nullptr;
            if (f1->MakeVertexSplitPolyEdge(s.edge, s.point, added, corner) != SM_SUCCESS || !corner)
                return;
            corner->AddFaceToList(const_cast<SmFace*>(s.face));
            corner->AddFaceNormal(s.normal);
            // each facet is a quad now, with the new corner where the edge was: connect it to the
            // corner across
            for (SmPolyFace* f : {f1, f2})
            {
                SmPolyEdge* from = nullptr;
                SmTArray<SmPolyEdge*> loop;
                f->GetOuterPolyLoop()->GetPolyEdges(loop);
                for (ULONG k = 0; k < loop.GetSize(); ++k)
                    if (loop[k]->GetStartPolyVertex() == corner)
                        from = loop[k];
                SmPolyEdge* to = f == f1 ? far1 : far2;
                SmPolyEdge* edge = nullptr;
                SmPolyLoop* new_loop = nullptr;
                SmPolyFace* new_face = nullptr;
                if (!from || f->MakeManifoldEdge(from, to, edge, new_loop, new_face) != SM_SUCCESS)
                    return;
                changed.insert(f);
                if (new_face)
                {
                    if (new_face->GetOriginalFace() != s.face)
                        new_face->SetOriginalFace(const_cast<SmFace*>(s.face), TRUE);
                    changed.insert(new_face);
                }
            }
        }
    }
}

}  // namespace

namespace smlibpy {

Tessellation tessellate(SmBrep* brep, const TessellateOptions& o)
{
    if (!brep)
        throw std::invalid_argument("tessellate: no body");
    if (o.algorithm != "auto" && o.algorithm != "grid" && o.algorithm != "halving")
        throw std::invalid_argument("algorithm must be 'auto', 'grid' or 'halving', not '" + o.algorithm + "'");
    if (o.algorithm == "halving" && (o.max_edge_length != 0.0 || o.max_aspect_ratio != 0.0))
        throw std::invalid_argument("the halving takes no max_edge_length or max_aspect_ratio: with them the kernel "
                                    "divides the faces down to a thousandth of their size");

    SmTessellationParams params;
    params.dChordHeightTol = o.chord_height_tolerance;
    params.dCurveAngleTolDeg = o.curve_angle_tolerance_deg;
    params.dSurfaceAngleTolDeg = o.surface_angle_tolerance_deg;
    params.dMaxEdgeLength = o.max_edge_length;
    params.dMaxAspectRatio = o.max_aspect_ratio;
    const SmTessAlgorithmType chosen =
        o.algorithm == "grid"      ? SM_TA_FASTER_TESSELLATION
        : o.algorithm == "halving" ? SM_TA_FEWER_POLYGONS
                                   : choose_algorithm(brep, o.chord_height_tolerance, o.surface_angle_tolerance_deg,
                                                      o.max_edge_length, o.max_aspect_ratio);
    Tessellation t;
    t.algorithm = algorithm_name(chosen);
    SmPyErrorTrail::clear();
    t.status = chosen == SM_TA_FASTER_TESSELLATION
                   ? SmApiTessellate(brep, t.mesh, params, o.allow_partial, nullptr, &t.report)
                   : tessellate_by_halving(brep, t.mesh, params, o.allow_partial, t.report);
    if (t.status == SM_SUCCESS && t.mesh && o.algorithm == "auto" && chosen == SM_TA_FASTER_TESSELLATION &&
        o.chord_height_tolerance > 0.0 && o.max_edge_length == 0.0 && o.max_aspect_ratio == 0.0 &&
        grid_misses_surface(t.mesh, o.chord_height_tolerance))
    {
        t.mesh->SetOKBackPtrs(FALSE);
        delete t.mesh;
        t.mesh = nullptr;
        t.report = SmTessellationReport();
        t.algorithm = algorithm_name(SM_TA_FEWER_POLYGONS);
        t.status = tessellate_by_halving(brep, t.mesh, params, o.allow_partial, t.report);
    }
    if (t.status == SM_SUCCESS && t.mesh)
        split_far_edges(t.mesh, o.chord_height_tolerance);
    return t;
}

std::string tessellation_algorithm(SmBrep* brep, double chord_height_tolerance, double surface_angle_tolerance_deg,
                                   double max_edge_length, double max_aspect_ratio)
{
    return algorithm_name(choose_algorithm(brep, chord_height_tolerance, surface_angle_tolerance_deg, max_edge_length,
                                           max_aspect_ratio));
}

double grid_deviation(const SmFace* face, double chord_height_tolerance, double surface_angle_tolerance_deg,
                      double max_edge_length)
{
    return face_grid_deviation(face, chord_height_tolerance, surface_angle_tolerance_deg, max_edge_length);
}

std::vector<int32_t> poly_face_indices(SmPolyBrep* poly, SmBrep* brep)
{
    SmTArray<SmFace*> faces;
    brep->GetFaces(faces);
    std::unordered_map<const SmFace*, int32_t> index;
    for (ULONG i = 0; i < faces.GetSize(); ++i)
        index[faces[i]] = static_cast<int32_t>(i);
    SmTArray<SmPolyFace*> poly_faces;
    poly->GetPolyFaces(poly_faces);
    std::vector<int32_t> out;
    out.reserve(poly_faces.GetSize());
    for (ULONG i = 0; i < poly_faces.GetSize(); ++i)
    {
        SmPolyLoop* loop = poly_faces[i]->GetOuterPolyLoop();
        if (!loop)
            continue;
        SmTArray<SmPolyEdge*> edges;
        loop->GetPolyEdges(edges);
        if (edges.GetSize() == 0)
            continue;
        auto it = index.find(poly_faces[i]->GetOriginalFace());
        out.push_back(it == index.end() ? -1 : it->second);
    }
    return out;
}

namespace {

struct FlatVertKey
{
    uint64_t x, y, z;
    bool operator==(const FlatVertKey& o) const noexcept { return x == o.x && y == o.y && z == o.z; }
};

struct FlatVertKeyHash
{
    size_t operator()(const FlatVertKey& k) const noexcept
    {
        size_t h = std::hash<uint64_t>{}(k.x);
        h ^= std::hash<uint64_t>{}(k.y) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= std::hash<uint64_t>{}(k.z) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        return h;
    }
};

inline FlatVertKey make_vert_key(const SmPoint3d& p) noexcept
{
    FlatVertKey k{};
    double dx = (p.x == 0.0) ? 0.0 : p.x;
    double dy = (p.y == 0.0) ? 0.0 : p.y;
    double dz = (p.z == 0.0) ? 0.0 : p.z;
    std::memcpy(&k.x, &dx, sizeof(double));
    std::memcpy(&k.y, &dy, sizeof(double));
    std::memcpy(&k.z, &dz, sizeof(double));
    return k;
}

class KernosFlatFaceCollector : public SmPolygonOutputCallback
{
public:
    FlatFaceMesh* target = nullptr;
    std::unordered_map<FlatVertKey, uint32_t, FlatVertKeyHash> vertMap;

    KernosFlatFaceCollector()
    {
        SetOutputType(SM_PO_TRIANGLES);
        SetGenerateNormals(TRUE);
    }

    void beginFace(FlatFaceMesh* mesh)
    {
        target = mesh;
        vertMap.clear();
    }

    uint32_t addVertex(const SmPoint3d& p)
    {
        FlatVertKey key = make_vert_key(p);
        auto [it, inserted] = vertMap.emplace(key, static_cast<uint32_t>(target->vertices.size() / 3));
        if (inserted)
        {
            target->vertices.push_back(p.x);
            target->vertices.push_back(p.y);
            target->vertices.push_back(p.z);
        }
        return it->second;
    }

    SmStatus OutputPolygon(ULONG /*lPolygonType*/, ULONG lNumPoints, SmPoint3d* aPolygonPoints,
                           SmVector3d* aPolygonNormals, SmPoint2d* /*aPolygonUVPoints*/, SmSurface* /*pSurface*/,
                           SmFace* /*pFace*/, SmGfxArraySet* /*pOptGfxSet*/) override
    {
        if (!target || lNumPoints < 3 || !aPolygonPoints)
            return SM_SUCCESS;
        const uint32_t i0 = addVertex(aPolygonPoints[0]);
        for (ULONG k = 1; k + 1 < lNumPoints; ++k)
        {
            const uint32_t i1 = addVertex(aPolygonPoints[k]);
            const uint32_t i2 = addVertex(aPolygonPoints[k + 1]);
            if (i0 == i1 || i1 == i2 || i2 == i0)
                continue;
            target->triangles.push_back(i0);
            target->triangles.push_back(i1);
            target->triangles.push_back(i2);
            if (aPolygonNormals)
            {
                const SmVector3d& n0 = aPolygonNormals[0];
                const SmVector3d& n1 = aPolygonNormals[k];
                const SmVector3d& n2 = aPolygonNormals[k + 1];
                target->normals.push_back(static_cast<float>(n0.x));
                target->normals.push_back(static_cast<float>(n0.y));
                target->normals.push_back(static_cast<float>(n0.z));
                target->normals.push_back(static_cast<float>(n1.x));
                target->normals.push_back(static_cast<float>(n1.y));
                target->normals.push_back(static_cast<float>(n1.z));
                target->normals.push_back(static_cast<float>(n2.x));
                target->normals.push_back(static_cast<float>(n2.y));
                target->normals.push_back(static_cast<float>(n2.z));
            }
        }
        return SM_SUCCESS;
    }
};

}  // namespace

bool face_meshes_analytic_direct(SmBrep* brep, const TessellateOptions& o, std::vector<FlatFaceMesh>& out,
                                 std::vector<uint8_t>* partialDone = nullptr)
{
#define KERNOS_BAIL() return false
#define KERNOS_BAIL_MSG(m) return false
    if (!brep || o.max_edge_length != 0.0 || o.max_aspect_ratio != 0.0)
        KERNOS_BAIL();

    auto dot3 = [](const SmVector3d& a, const SmVector3d& b) -> double {
        return a.x * b.x + a.y * b.y + a.z * b.z;
    };

    SmTArray<SmFace*> faces;
    brep->GetFaces(faces);
    const ULONG nFaces = faces.GetSize();
    if (nFaces == 0)
    {
        out.clear();
        if (partialDone)
            partialDone->clear();
        return true;
    }

    enum class AnalyticKind { Plane, Cylinder, Fallback };
    struct AnalyticFaceInfo
    {
        AnalyticKind kind = AnalyticKind::Fallback;
        SmPoint3d origin;
        SmVector3d xAxis;
        SmVector3d yAxis;
        SmVector3d zAxis;
        double radius = 0.0;
        bool useEvalNormal = false;
    };
    std::vector<AnalyticFaceInfo> faceInfos;
    faceInfos.reserve(nFaces);
    ULONG eligibleCount = 0;

    for (ULONG i = 0; i < nFaces; ++i)
    {
        SmFace* f = faces[i];
        SmSurface* srf = f ? f->GetSurface() : nullptr;
        AnalyticFaceInfo info;
        if (srf)
        {
            const SM_TYPE ty = srf->GetType();
            if (ty == SmPlane_TYPE)
            {
                const SmAxis2Placement& pos = static_cast<SmPlane*>(srf)->GetPosition();
                info.kind = AnalyticKind::Plane;
                info.origin = pos.GetOrigin();
                info.xAxis = pos.GetXAxis();
                info.yAxis = pos.GetYAxis();
                info.zAxis = pos.GetZAxis();
            }
            else if (ty == SmCylinder_TYPE || (ty == SmCone_TYPE && static_cast<SmCone*>(srf)->IsCylinder()))
            {
                SmCone* cone = static_cast<SmCone*>(srf);
                const double r = cone->GetBotRadius();
                if (r > 1e-9)
                {
                    info.kind = AnalyticKind::Cylinder;
                    info.origin = cone->GetOrigin();
                    info.xAxis = cone->GetXAxis();
                    info.yAxis = cone->GetYAxis();
                    info.zAxis = cone->GetZAxis();
                    info.radius = r;
                }
            }
            else if (ty == SmSurfOfExtrusion_TYPE)
            {
                SmSurfOfExtrusion* ext = static_cast<SmSurfOfExtrusion*>(srf);
                SmBSplineCurve* gen = ext->GetGenCurve();
                SmVector3d dir = ext->GetExtrusionVector();
                const double dLen = dir.Length();
                if (gen && dLen > 1e-12)
                {
                    dir = dir * (1.0 / dLen);
                    if (gen->GetType() == SmLine_TYPE)
                    {
                        SmPoint3d p0;
                        SmVector3d lDir;
                        SmExtent1d dom;
                        SmBoolean io = FALSE;
                        if (static_cast<SmLine*>(gen)->GetCanonical(p0, lDir, &dom, &io) == SM_SUCCESS)
                        {
                            const double lLen = lDir.Length();
                            if (lLen > 1e-12)
                            {
                                lDir = lDir * (1.0 / lLen);
                                SmVector3d n = lDir * dir;
                                const double nLen = n.Length();
                                if (nLen > 1e-6)
                                {
                                    n = n * (1.0 / nLen);
                                    SmVector3d yAx = n * lDir;
                                    const double yLen = yAx.Length();
                                    if (yLen > 1e-12)
                                    {
                                        yAx = yAx * (1.0 / yLen);
                                        info.kind = AnalyticKind::Plane;
                                        info.origin = p0;
                                        info.xAxis = lDir;
                                        info.yAxis = yAx;
                                        info.zAxis = n;
                                        info.useEvalNormal = true;
                                    }
                                }
                            }
                        }
                    }
                    else if (gen->GetType() == SmCircle_TYPE)
                    {
                        SmCircle* cir = static_cast<SmCircle*>(gen);
                        const SmAxis2Placement& pos = cir->GetPosition();
                        const SmVector3d zAx = pos.GetZAxis();
                        const double r = cir->GetRadius();
                        if (std::abs(dot3(dir, zAx)) >= 1.0 - 1e-5 && r > 1e-9)
                        {
                            info.kind = AnalyticKind::Cylinder;
                            info.origin = pos.GetOrigin();
                            info.xAxis = pos.GetXAxis();
                            info.yAxis = pos.GetYAxis();
                            info.zAxis = zAx;
                            info.radius = r;
                        }
                    }
                }
            }
        }
        if (info.kind != AnalyticKind::Fallback)
            ++eligibleCount;
        else if (!partialDone)
            KERNOS_BAIL();
        faceInfos.push_back(info);
    }
    if (eligibleCount == 0)
        return false;

    // Discretize every unique B-Rep edge ONCE so adjacent faces share bit-for-bit identical 3D vertices.
    SmTArray<SmEdge*> edges;
    brep->GetEdges(edges);
    std::unordered_map<const SmEdge*, std::vector<SmPoint3d>> edgeSamples;
    edgeSamples.reserve(edges.GetSize() * 2);

#define KERNOS_EDGE_SKIP() do { if (partialDone) continue; return false; } while (0)
    for (ULONG ei = 0; ei < edges.GetSize(); ++ei)
    {
        SmEdge* edge = edges[ei];
        if (!edge)
            KERNOS_EDGE_SKIP();
        SmCurve* curve = edge->GetCurve();
        SmVertex* vStart = edge->GetStartVertex();
        SmVertex* vEnd = edge->GetEndVertex();
        if (!curve)
            KERNOS_EDGE_SKIP();

        const SM_TYPE cty = curve->GetType();

        if (cty == SmLine_TYPE)
        {
            if (!vStart || !vEnd)
                KERNOS_EDGE_SKIP();
            edgeSamples.emplace(edge, std::vector<SmPoint3d>{vStart->GetPoint(), vEnd->GetPoint()});
            continue;
        }

        if (cty == SmCircle_TYPE)
        {
            SmCircle* cir = static_cast<SmCircle*>(curve);
            const double R = cir->GetRadius();
            if (!(R > 1e-9))
                KERNOS_EDGE_SKIP();
            SmExtent1d iv = edge->GetInterval();
            if (iv.GetMax() <= iv.GetMin())
                iv = curve->GetNaturalInterval();
            const double t0 = iv.GetMin();
            const double t1 = iv.GetMax();
            if (!(t1 > t0))
                KERNOS_EDGE_SKIP();

            const bool closed = (vStart && vEnd && vStart == vEnd);
            SmPoint3d pStart, pEnd, pMid;
            if (vStart)
                pStart = vStart->GetPoint();
            else if (curve->EvaluatePoint(t0, pStart) != SM_SUCCESS)
                KERNOS_EDGE_SKIP();
            if (vEnd)
                pEnd = vEnd->GetPoint();
            else if (closed)
                pEnd = pStart;
            else if (curve->EvaluatePoint(t1, pEnd) != SM_SUCCESS)
                KERNOS_EDGE_SKIP();
            if (curve->EvaluatePoint(0.5 * (t0 + t1), pMid) != SM_SUCCESS)
                KERNOS_EDGE_SKIP();

            // Estimate sweep angle from actual curve points (for subdivision count only).
            double sweepDeg = 360.0;
            if (!closed)
            {
                const SmPoint3d cOrg = cir->GetPosition().GetOrigin();
                SmVector3d v0 = pStart - cOrg;
                SmVector3d vm = pMid - cOrg;
                SmVector3d v1 = pEnd - cOrg;
                const double l0 = v0.Length(), lm = vm.Length(), l1 = v1.Length();
                if (l0 > 1e-9 && lm > 1e-9 && l1 > 1e-9)
                {
                    const double c1 = std::max(-1.0, std::min(1.0, dot3(v0, vm) / (l0 * lm)));
                    const double c2 = std::max(-1.0, std::min(1.0, dot3(vm, v1) / (lm * l1)));
                    sweepDeg = (std::acos(c1) + std::acos(c2)) * (180.0 / kPi);
                }
            }
            if (sweepDeg < 1e-3)
                sweepDeg = 360.0;

            double maxStepDeg = 360.0;
            if (o.curve_angle_tolerance_deg > 0.0)
                maxStepDeg = std::min(maxStepDeg, o.curve_angle_tolerance_deg);
            if (o.chord_height_tolerance > 0.0 && R > o.chord_height_tolerance)
            {
                const double cosHalf = std::max(-1.0, std::min(1.0, 1.0 - o.chord_height_tolerance / R));
                const double chordDeg = 2.0 * std::acos(cosHalf) * (180.0 / kPi);
                if (chordDeg > 1e-3)
                    maxStepDeg = std::min(maxStepDeg, chordDeg);
            }
            const int minSegs = closed ? 8 : 2;
            const int segs = std::max(minSegs, static_cast<int>(std::ceil(sweepDeg / std::max(maxStepDeg, 1.0))));

            std::vector<SmPoint3d> pts;
            pts.reserve(static_cast<size_t>(segs) + 1);
            pts.push_back(pStart);
            bool evalOk = true;
            for (int k = 1; k < segs; ++k)
            {
                const double tk = t0 + (t1 - t0) * (static_cast<double>(k) / segs);
                SmPoint3d pk;
                if (curve->EvaluatePoint(tk, pk) != SM_SUCCESS)
                {
                    evalOk = false;
                    break;
                }
                pts.push_back(pk);
            }
            if (!evalOk)
                KERNOS_EDGE_SKIP();
            pts.push_back(pEnd);
            edgeSamples.emplace(edge, std::move(pts));
            continue;
        }

        // Non-line/non-circle edge (ellipse, spline, etc.) -> fall back for adjacent faces.
        KERNOS_EDGE_SKIP();
    }
#undef KERNOS_EDGE_SKIP

    auto collectLoopPoints = [&](SmLoopuse* lu, std::vector<SmPoint3d>& loopPts) -> bool {
        loopPts.clear();
        SmTArray<SmEdgeuse*> eus;
        lu->GetEdgeuses(eus);
        if (eus.GetSize() == 0)
            return false;
        for (ULONG k = 0; k < eus.GetSize(); ++k)
        {
            SmEdgeuse* eu = eus[k];
            SmEdge* edge = eu ? eu->GetEdge() : nullptr;
            if (!edge)
                return false;
            auto it = edgeSamples.find(edge);
            if (it == edgeSamples.end() || it->second.size() < 2)
                return false;
            const auto& pts = it->second;
            const bool rev = (eu->GetOrientation() == SM_OT_OPPOSITE);
            if (!rev)
            {
                for (size_t pi = 0; pi + 1 < pts.size(); ++pi)
                    loopPts.push_back(pts[pi]);
            }
            else
            {
                for (size_t pi = pts.size() - 1; pi > 0; --pi)
                    loopPts.push_back(pts[pi]);
            }
        }
        return loopPts.size() >= 3;
    };

    out.clear();
    out.resize(nFaces);
    if (partialDone)
        partialDone->assign(nFaces, 0);

    auto tessOneFace = [&](ULONG fi) -> bool {
        const AnalyticFaceInfo& info = faceInfos[fi];
        if (info.kind == AnalyticKind::Fallback)
            return false;
        SmFace* f = faces[fi];
        SmFaceuse* fu = f->GetUpwardFaceuse();
        if (!fu)
            KERNOS_BAIL();
        const bool bReverse = (fu->GetShell()->GetRegion() != brep->GetInfiniteRegion());
        SmSurface* srf = f->GetSurface();
        FlatFaceMesh& fm = out[fi];

        if (info.kind == AnalyticKind::Plane)
        {
            const SmPoint3d origin = info.origin;
            const SmVector3d xAxis = info.xAxis;
            const SmVector3d yAxis = info.yAxis;
            SmVector3d normal = info.zAxis;
            if (info.useEvalNormal)
            {
                const SmExtent2d uvDom = f->GetUVDomain();
                const SmPoint2d uvMid(0.5 * (uvDom.GetUMin() + uvDom.GetUMax()),
                                      0.5 * (uvDom.GetVMin() + uvDom.GetVMax()));
                SmVector3d evalN;
                if (srf->EvaluateNormal(uvMid, TRUE, TRUE, evalN) != SM_SUCCESS)
                    KERNOS_BAIL();
                normal = evalN;
            }
            if (bReverse)
                normal = -normal;
            // True if Earcut2D CCW winding in (xAxis, yAxis) (whose geometric normal is +info.zAxis)
            // is opposite to the target outward normal.
            const bool flipWinding = (dot3(info.zAxis, normal) < 0.0);

            SmTArray<SmLoopuse*> loops;
            f->GetUpwardLoopuses(loops);
            if (loops.GetSize() == 0)
                KERNOS_BAIL();

            struct PlaneLoop
            {
                std::vector<SmPoint3d> pts3d;
                std::vector<kernos::Vec2> pts2d;
                double absArea = 0.0;
                double minX = 1e300, maxX = -1e300, minY = 1e300, maxY = -1e300;
            };
            std::vector<PlaneLoop> pLoops;
            pLoops.reserve(loops.GetSize());
            size_t outerIdx = 0;
            double maxArea = -1.0;

            for (ULONG li = 0; li < loops.GetSize(); ++li)
            {
                PlaneLoop pl;
                if (!collectLoopPoints(loops[li], pl.pts3d))
                    KERNOS_BAIL();
                pl.pts2d.reserve(pl.pts3d.size());
                for (const SmPoint3d& p : pl.pts3d)
                {
                    const SmVector3d d = p - origin;
                    const double u = dot3(d, xAxis);
                    const double v = dot3(d, yAxis);
                    pl.pts2d.push_back(kernos::Vec2{u, v});
                    if (u < pl.minX) pl.minX = u;
                    if (u > pl.maxX) pl.maxX = u;
                    if (v < pl.minY) pl.minY = v;
                    if (v > pl.maxY) pl.maxY = v;
                }
                double area2 = 0.0;
                const size_t n = pl.pts2d.size();
                for (size_t i = 0, j = n - 1; i < n; j = i++)
                    area2 += (pl.pts2d[j].x * pl.pts2d[i].y - pl.pts2d[i].x * pl.pts2d[j].y);
                pl.absArea = std::abs(area2);
                if (pl.absArea > maxArea)
                {
                    maxArea = pl.absArea;
                    outerIdx = pLoops.size();
                }
                pLoops.push_back(std::move(pl));
            }
            if (maxArea <= 1e-12)
                KERNOS_BAIL();

            // Ensure all other loops sit inside the outer loop's bbox (no disjoint multi-island planar faces).
            const PlaneLoop& outerLoop = pLoops[outerIdx];
            const double pad = std::max(1e-4, 1e-4 * std::max(outerLoop.maxX - outerLoop.minX, outerLoop.maxY - outerLoop.minY));
            for (size_t li = 0; li < pLoops.size(); ++li)
            {
                if (li == outerIdx)
                    continue;
                if (pLoops[li].minX < outerLoop.minX - pad || pLoops[li].maxX > outerLoop.maxX + pad ||
                    pLoops[li].minY < outerLoop.minY - pad || pLoops[li].maxY > outerLoop.maxY + pad)
                    KERNOS_BAIL();
            }

            std::vector<std::vector<kernos::Vec2>> rings;
            rings.reserve(pLoops.size());
            size_t totalVerts = 0;
            for (const auto& pl : pLoops)
                totalVerts += pl.pts3d.size();

            fm.vertices.reserve(totalVerts * 3);
            rings.push_back(pLoops[outerIdx].pts2d);
            for (const SmPoint3d& p : pLoops[outerIdx].pts3d)
            {
                fm.vertices.push_back(p.x);
                fm.vertices.push_back(p.y);
                fm.vertices.push_back(p.z);
            }
            for (size_t li = 0; li < pLoops.size(); ++li)
            {
                if (li == outerIdx)
                    continue;
                rings.push_back(pLoops[li].pts2d);
                for (const SmPoint3d& p : pLoops[li].pts3d)
                {
                    fm.vertices.push_back(p.x);
                    fm.vertices.push_back(p.y);
                    fm.vertices.push_back(p.z);
                }
            }

            kernos::Earcut2D earcut;
            earcut.run(rings);
            if (earcut.indices.size() < 3 || (earcut.indices.size() % 3) != 0)
                KERNOS_BAIL();

            const size_t nTris = earcut.indices.size() / 3;
            fm.triangles.reserve(earcut.indices.size());
            fm.normals.reserve(nTris * 9);
            const float nx = static_cast<float>(normal.x);
            const float ny = static_cast<float>(normal.y);
            const float nz = static_cast<float>(normal.z);
            for (size_t ti = 0; ti < nTris; ++ti)
            {
                const uint32_t i0 = earcut.indices[ti * 3 + 0];
                const uint32_t i1 = flipWinding ? earcut.indices[ti * 3 + 2] : earcut.indices[ti * 3 + 1];
                const uint32_t i2 = flipWinding ? earcut.indices[ti * 3 + 1] : earcut.indices[ti * 3 + 2];
                fm.triangles.push_back(i0);
                fm.triangles.push_back(i1);
                fm.triangles.push_back(i2);
                fm.normals.push_back(nx); fm.normals.push_back(ny); fm.normals.push_back(nz);
                fm.normals.push_back(nx); fm.normals.push_back(ny); fm.normals.push_back(nz);
                fm.normals.push_back(nx); fm.normals.push_back(ny); fm.normals.push_back(nz);
            }
            return true;
        }

        // AnalyticKind::Cylinder: simple 2-end cylinder (full 360° hole/boss or partial cylindrical arc).
        const SmPoint3d origin = info.origin;
        const SmVector3d xAxis = info.xAxis;
        const SmVector3d yAxis = info.yAxis;
        const SmVector3d zAxis = info.zAxis;
        const double R = info.radius;

        SmTArray<SmLoopuse*> loops;
        f->GetUpwardLoopuses(loops);
        // Handle either 1 loop (partial cylinder or seam-connected full cylinder) or 2 loops (2 disjoint circle loops).
        if (loops.GetSize() < 1 || loops.GetSize() > 2)
            KERNOS_BAIL();

        struct CylPt
        {
            SmPoint3d p;
            double theta;
            double z;
        };
        std::vector<CylPt> allPts;
        double zMin = 1e300, zMax = -1e300;
        for (ULONG li = 0; li < loops.GetSize(); ++li)
        {
            std::vector<SmPoint3d> lpts;
            if (!collectLoopPoints(loops[li], lpts))
                KERNOS_BAIL();
            for (const SmPoint3d& p : lpts)
            {
                const SmVector3d d = p - origin;
                const double z = dot3(d, zAxis);
                const double cx = dot3(d, xAxis);
                const double cy = dot3(d, yAxis);
                const double rErr = std::abs(std::hypot(cx, cy) - R);
                if (rErr > std::max(1e-3, 1e-2 * R))
                    KERNOS_BAIL();
                if (z < zMin) zMin = z;
                if (z > zMax) zMax = z;
                allPts.push_back(CylPt{p, std::atan2(cy, cx), z});
            }
        }
        if (zMax - zMin <= 1e-7)
            KERNOS_BAIL();

        const double zTol = std::max(1e-5, (zMax - zMin) * 1e-4);
        std::vector<CylPt> bot, top;
        bot.reserve(allPts.size() / 2 + 2);
        top.reserve(allPts.size() / 2 + 2);
        for (const CylPt& cp : allPts)
        {
            if (std::abs(cp.z - zMin) <= zTol)
                bot.push_back(cp);
            else if (std::abs(cp.z - zMax) <= zTol)
                top.push_back(cp);
            else
                KERNOS_BAIL();
        }
        if (bot.size() < 3 || top.size() < 3)
            KERNOS_BAIL();

        // Deduplicate vertices at the exact same angle on each ring (seam vertices appear twice in 1-loop full cylinders).
        auto dedupRing = [&](std::vector<CylPt>& ring) {
            std::sort(ring.begin(), ring.end(), [](const CylPt& a, const CylPt& b) { return a.theta < b.theta; });
            std::vector<CylPt> uniq;
            uniq.reserve(ring.size());
            for (const CylPt& cp : ring)
            {
                if (!uniq.empty() && std::abs(cp.theta - uniq.back().theta) < 1e-6)
                    continue;
                uniq.push_back(cp);
            }
            if (uniq.size() >= 2 && std::abs((uniq.back().theta - uniq.front().theta) - 2.0 * kPi) < 1e-5)
                uniq.pop_back();
            ring = std::move(uniq);
        };
        dedupRing(bot);
        dedupRing(top);
        if (bot.size() < 3 || top.size() < 3)
            return false;

        // Detect full 360° cylinder vs partial arc by checking max angular gap between consecutive samples.
        auto maxGap = [](const std::vector<CylPt>& ring) {
            double g = 0.0;
            for (size_t i = 0; i + 1 < ring.size(); ++i)
                g = std::max(g, ring[i + 1].theta - ring[i].theta);
            g = std::max(g, (ring.front().theta + 2.0 * kPi) - ring.back().theta);
            return g;
        };
        const double maxStepRad = std::max(o.curve_angle_tolerance_deg > 0.0 ? o.curve_angle_tolerance_deg : 25.0, 15.0) * (kPi / 180.0);
        const bool isFullCircle = (maxGap(bot) <= maxStepRad * 1.6 && maxGap(top) <= maxStepRad * 1.6);

        if (!isFullCircle)
        {
            // Partial arc: rotate sorted ring so the largest angular gap sits at the wrap boundary.
            auto splitAtGap = [](std::vector<CylPt>& ring) {
                size_t bestIdx = ring.size() - 1;
                double bestGap = (ring.front().theta + 2.0 * kPi) - ring.back().theta;
                for (size_t i = 0; i + 1 < ring.size(); ++i)
                {
                    const double g = ring[i + 1].theta - ring[i].theta;
                    if (g > bestGap) { bestGap = g; bestIdx = i; }
                }
                if (bestIdx + 1 < ring.size())
                {
                    std::rotate(ring.begin(), ring.begin() + static_cast<std::ptrdiff_t>(bestIdx + 1), ring.end());
                    for (size_t i = 1; i < ring.size(); ++i)
                        while (ring[i].theta < ring[i - 1].theta)
                            ring[i].theta += 2.0 * kPi;
                }
            };
            splitAtGap(bot);
            splitAtGap(top);
            // Align top's starting theta to bot's starting theta modulo 2*pi.
            while (top.front().theta - bot.front().theta > kPi)
                for (auto& cp : top) cp.theta -= 2.0 * kPi;
            while (top.front().theta - bot.front().theta < -kPi)
                for (auto& cp : top) cp.theta += 2.0 * kPi;
            if (std::abs(bot.front().theta - top.front().theta) > 1e-3 ||
                std::abs(bot.back().theta - top.back().theta) > 1e-3)
                return false;
        }

        // Determine outward radial normal sign (+1 boss, -1 hole) via SMLib's own EvaluateNormal at UV midpoint.
        const SmExtent2d uvDom = f->GetUVDomain();
        const SmPoint2d uvMid(0.5 * (uvDom.GetUMin() + uvDom.GetUMax()), 0.5 * (uvDom.GetVMin() + uvDom.GetVMax()));
        SmPoint3d midP;
        SmVector3d midN;
        if (srf->EvaluatePoint(uvMid, midP) != SM_SUCCESS || srf->EvaluateNormal(uvMid, TRUE, TRUE, midN) != SM_SUCCESS)
            return false;
        if (bReverse)
            midN = -midN;
        const SmVector3d midD = midP - origin;
        const SmVector3d midRad = midD - zAxis * dot3(midD, zAxis);
        const double radialSign = dot3(midN, midRad) >= 0.0 ? 1.0 : -1.0;

        // Build vertex array: [bot[0..nb-1], top[0..nt-1]]
        const uint32_t nb = static_cast<uint32_t>(bot.size());
        const uint32_t nt = static_cast<uint32_t>(top.size());
        fm.vertices.reserve((nb + nt) * 3);
        std::vector<SmVector3d> vNorms;
        vNorms.reserve(nb + nt);
        auto pushCylVert = [&](const CylPt& cp) {
            fm.vertices.push_back(cp.p.x);
            fm.vertices.push_back(cp.p.y);
            fm.vertices.push_back(cp.p.z);
            SmVector3d d = cp.p - origin;
            SmVector3d rn = d - zAxis * dot3(d, zAxis);
            const double len = rn.Length();
            if (len > 1e-12)
                rn = rn * (radialSign / len);
            vNorms.push_back(rn);
        };
        for (const auto& cp : bot) pushCylVert(cp);
        for (const auto& cp : top) pushCylVert(cp);

        const size_t botSteps = isFullCircle ? nb : (nb - 1);
        const size_t topSteps = isFullCircle ? nt : (nt - 1);
        fm.triangles.reserve((botSteps + topSteps) * 3);
        fm.normals.reserve((botSteps + topSteps) * 9);

        auto botThetaAt = [&](size_t idx) -> double {
            return idx < nb ? bot[idx].theta : (bot[0].theta + 2.0 * kPi);
        };
        auto topThetaAt = [&](size_t idx) -> double {
            return idx < nt ? top[idx].theta : (top[0].theta + 2.0 * kPi);
        };
        auto emitTri = [&](uint32_t a, uint32_t b, uint32_t c) {
            const SmPoint3d pa(fm.vertices[a * 3], fm.vertices[a * 3 + 1], fm.vertices[a * 3 + 2]);
            const SmPoint3d pb(fm.vertices[b * 3], fm.vertices[b * 3 + 1], fm.vertices[b * 3 + 2]);
            const SmPoint3d pc(fm.vertices[c * 3], fm.vertices[c * 3 + 1], fm.vertices[c * 3 + 2]);
            const SmVector3d triN = (pb - pa) * (pc - pa);
            const SmVector3d avgN = vNorms[a] + vNorms[b] + vNorms[c];
            if (dot3(triN, avgN) < 0.0)
                std::swap(b, c);
            fm.triangles.push_back(a);
            fm.triangles.push_back(b);
            fm.triangles.push_back(c);
            for (uint32_t idx : {a, b, c})
            {
                fm.normals.push_back(static_cast<float>(vNorms[idx].x));
                fm.normals.push_back(static_cast<float>(vNorms[idx].y));
                fm.normals.push_back(static_cast<float>(vNorms[idx].z));
            }
        };

        size_t i = 0, j = 0;
        while (i < botSteps || j < topSteps)
        {
            const uint32_t bi = static_cast<uint32_t>(i % nb);
            const uint32_t tj = static_cast<uint32_t>(nb + (j % nt));
            if (i < botSteps && (j >= topSteps || botThetaAt(i + 1) <= topThetaAt(j + 1)))
            {
                const uint32_t bi1 = static_cast<uint32_t>((i + 1) % nb);
                emitTri(bi, bi1, tj);
                ++i;
            }
            else
            {
                const uint32_t tj1 = static_cast<uint32_t>(nb + ((j + 1) % nt));
                emitTri(bi, tj1, tj);
                ++j;
            }
        }
        return true;
    };

    bool allDone = true;
    for (ULONG fi = 0; fi < nFaces; ++fi)
    {
        if (tessOneFace(fi))
        {
            if (partialDone)
                (*partialDone)[fi] = 1;
        }
        else
        {
            out[fi] = FlatFaceMesh{};
            allDone = false;
            if (!partialDone)
                return false;
        }
    }

    return allDone;
#undef KERNOS_BAIL
#undef KERNOS_BAIL_MSG
}

bool face_meshes_fast(SmBrep* brep, const TessellateOptions& o, std::vector<FlatFaceMesh>& out)
{
    if (!brep)
        return false;
    // Kernos zero-copy, zero-edge-split analytic fast path (planes + simple cylinders),
    // with per-face hybrid fallback so mixed BReps (e.g. filleted solids / imported STEPs)
    // only run SmTess on their non-analytic faces.
    std::vector<uint8_t> faceDone;
    if (face_meshes_analytic_direct(brep, o, out, &faceDone))
        return true;

    SmTArray<SmFace*> origFaces;
    brep->GetFaces(origFaces);
    const ULONG nFaces = origFaces.GetSize();
    if (nFaces == 0)
    {
        out.clear();
        return true;
    }

    bool hasBSpline = false;
    for (ULONG i = 0; i < nFaces; ++i)
    {
        SmSurface* srf = origFaces[i] ? origFaces[i]->GetSurface() : nullptr;
        if (!srf)
            return false;
        if (srf->IsKindOf(SmBSplineSurface_TYPE))
            hasBSpline = true;
    }

    const SmTessAlgorithmType chosen =
        o.algorithm == "grid"      ? SM_TA_FASTER_TESSELLATION
        : o.algorithm == "halving" ? SM_TA_FEWER_POLYGONS
                                   : choose_algorithm(brep, o.chord_height_tolerance, o.surface_angle_tolerance_deg,
                                                      o.max_edge_length, o.max_aspect_ratio);
    if (chosen != SM_TA_FASTER_TESSELLATION)
        return false;

    double dMaxEdgeLength = o.max_edge_length;
    if (dMaxEdgeLength < 0.0)
    {
        SmExtent3d brepBBox;
        brep->CalculateBoundingBox(brepBBox);
        double size = brepBBox.GetSize().Length();
        if (size >= 1.0e15 || size <= 0.0)
            size = 1.0;
        dMaxEdgeLength = -0.025 * size * dMaxEdgeLength;
    }

    const SmContext& crContext = *brep->GetContext();
    SmTemporaryChangeValue<SmBoolean> sDoingBool(SM_CONST_CAST(SmContext*, &crContext)->GetDoingBooleanRef(), TRUE);

    SmCurveTessDriver sCrvTess(0, o.chord_height_tolerance, o.curve_angle_tolerance_deg, dMaxEdgeLength, 0.0001, FALSE);
    SmSurfaceTessDriver sSrfTess(o.chord_height_tolerance, o.surface_angle_tolerance_deg, dMaxEdgeLength, 0.0, 0.001,
                                 o.max_aspect_ratio);
    SmTess sTess(crContext, sCrvTess, sSrfTess);
    sTess.SetAdvancingFront(FALSE);

    const bool hasPartial = (faceDone.size() == nFaces && out.size() == nFaces);
    if (hasPartial)
    {
        SmTArray<SmFace*> fallbackOrig;
        std::vector<ULONG> fallbackIndices;
        std::vector<bool> fallbackOrigRev;
        for (ULONG i = 0; i < nFaces; ++i)
        {
            if (faceDone[i])
                continue;
            SmFace* f = origFaces[i];
            SmFaceuse* fu = f ? f->GetUpwardFaceuse() : nullptr;
            if (!fu)
                continue;
            fallbackOrig.Add(f);
            fallbackIndices.push_back(i);
            fallbackOrigRev.push_back(fu->GetShell()->GetRegion() != brep->GetInfiniteRegion());
        }

        if (fallbackOrig.GetSize() > 0 && fallbackOrig.GetSize() < nFaces)
        {
            SmBrep* pMiniBrep = new (crContext) SmBrep();
            SmTArray<SmFace*> miniFaces;
            if (brep->CopyFaces(fallbackOrig, pMiniBrep, &miniFaces, FALSE) == SM_SUCCESS &&
                miniFaces.GetSize() == fallbackOrig.GetSize())
            {
                if (hasBSpline)
                    move_trims_into_domains(pMiniBrep);
                SmBoolean bMiniFailed = FALSE;
                SmTArray<SmStatus> sMiniStatuses;
                // SmTess takes ownership of pMiniBrep inside Phase1SetupBrep and deletes it in ~SmTess().
                if (sTess.Phase1SetupBrep(pMiniBrep, bMiniFailed, NULL, &sMiniStatuses) == SM_SUCCESS)
                {
                    bool allStatusesOk = true;
                    for (ULONG i = 0; i < sMiniStatuses.GetSize(); ++i)
                    {
                        if (sMiniStatuses[i] != SM_SUCCESS)
                        {
                            allStatusesOk = false;
                            break;
                        }
                    }
                    if (allStatusesOk)
                    {
                        KernosFlatFaceCollector collector;
                        bool miniOk = true;
                        for (ULONG i = 0; i < miniFaces.GetSize(); ++i)
                        {
                            SmFace* pFace = miniFaces[i];
                            const ULONG oi = fallbackIndices[i];
                            SmFaceuse* mfu = pFace ? pFace->GetUpwardFaceuse() : nullptr;
                            const bool miniRev = mfu && (mfu->GetShell()->GetRegion() != pMiniBrep->GetInfiniteRegion());
                            if (sTess.Phase2CreateFacePolygons(pFace) != SM_SUCCESS)
                            {
                                miniOk = false;
                                break;
                            }
                            collector.beginFace(&out[oi]);
                            SmStatus outStat = sTess.OutputFacePolygons(pFace, collector, NULL);
                            sTess.Phase3DeleteFacePolygons(pFace);
                            if (outStat != SM_SUCCESS)
                            {
                                miniOk = false;
                                break;
                            }
                            if (miniRev != fallbackOrigRev[i])
                            {
                                FlatFaceMesh& fm = out[oi];
                                for (size_t t = 0; t + 2 < fm.triangles.size(); t += 3)
                                    std::swap(fm.triangles[t + 1], fm.triangles[t + 2]);
                                for (size_t n = 0; n < fm.normals.size(); ++n)
                                    fm.normals[n] = -fm.normals[n];
                            }
                        }
                        if (miniOk)
                            return true;
                    }
                }
                else
                {
                    // Phase1SetupBrep already owns pMiniBrep on entry in SMLib, do not double-delete
                }
            }
            else
            {
                delete pMiniBrep;
            }
            // Fall through to full-BRep SmTess if mini-BRep extraction failed
            out.clear();
        }
    }

    SmTess sFullTess(crContext, sCrvTess, sSrfTess);
    sFullTess.SetAdvancingFront(FALSE);

    SmCopyBrepMap sCopyBrepMap;
    SmBrep* pCopyBrep = new (crContext) SmBrep(*brep, &sCopyBrepMap);
    if (hasBSpline)
        move_trims_into_domains(pCopyBrep);
    SmTArray<SmFace*> copyFaces;
    pCopyBrep->GetFaces(copyFaces);
    if (copyFaces.GetSize() != nFaces)
    {
        delete pCopyBrep;
        return false;
    }

    std::unordered_map<const SmFace*, ULONG> origIndex;
    origIndex.reserve(nFaces);
    for (ULONG i = 0; i < nFaces; ++i)
        origIndex.emplace(origFaces[i], i);

    std::vector<ULONG> copyToOrig(nFaces, 0);
    for (ULONG i = 0; i < nFaces; ++i)
    {
        auto it = origIndex.find(static_cast<SmFace*>(sCopyBrepMap.GetAt(copyFaces[i])));
        if (it == origIndex.end())
        {
            delete pCopyBrep;
            return false;
        }
        copyToOrig[i] = it->second;
    }

    SmBoolean bFailedFaces = FALSE;
    SmTArray<SmStatus> sBoundaryStatuses;
    // SmTess takes ownership of pCopyBrep inside Phase1SetupBrep and deletes it in ~SmTess().
    if (sFullTess.Phase1SetupBrep(pCopyBrep, bFailedFaces, NULL, &sBoundaryStatuses) != SM_SUCCESS)
    {
        return false;
    }
    for (ULONG i = 0; i < sBoundaryStatuses.GetSize(); ++i)
    {
        if (sBoundaryStatuses[i] != SM_SUCCESS)
        {
            return false;
        }
    }

    out.clear();
    out.resize(nFaces);
    KernosFlatFaceCollector collector;
    for (ULONG i = 0; i < nFaces; ++i)
    {
        const ULONG oi = copyToOrig[i];
        SmFace* pFace = copyFaces[i];
        if (sFullTess.Phase2CreateFacePolygons(pFace) != SM_SUCCESS)
        {
            out.clear();
            return false;
        }
        collector.beginFace(&out[oi]);
        SmStatus outStat = sFullTess.OutputFacePolygons(pFace, collector, NULL);
        sFullTess.Phase3DeleteFacePolygons(pFace);
        if (outStat != SM_SUCCESS)
        {
            out.clear();
            return false;
        }
    }

    return true;
}

bool face_meshes_subset(SmBrep* brep, const TessellateOptions& o,
                        const std::vector<uint32_t>& face_indices, std::vector<FlatFaceMesh>& out)
{
    if (!brep)
        return false;
    out.clear();
    if (face_indices.empty())
        return true;

    SmTArray<SmFace*> origFaces;
    brep->GetFaces(origFaces);
    const ULONG nFaces = origFaces.GetSize();
    SmTArray<SmFace*> selected;
    selected.SetSize(0);
    for (uint32_t idx : face_indices)
    {
        if (idx >= nFaces || !origFaces[idx])
            return false;
        selected.Add(origFaces[idx]);
    }

    const SmContext& crContext = *brep->GetContext();
    SmBrep* pMiniBrep = new (crContext) SmBrep();
    SmTArray<SmFace*> miniFaces;
    if (brep->CopyFaces(selected, pMiniBrep, &miniFaces, FALSE) != SM_SUCCESS ||
        miniFaces.GetSize() != selected.GetSize())
    {
        delete pMiniBrep;
        return false;
    }

    // Preserve face orientation flags from the original solid on the copied mini-BRep.
    for (ULONG i = 0; i < selected.GetSize(); ++i)
    {
        SmFaceuse* origFu = selected[i]->GetUpwardFaceuse();
        SmFaceuse* miniFu = miniFaces[i] ? miniFaces[i]->GetUpwardFaceuse() : nullptr;
        if (origFu && miniFu)
        {
            const bool origRev = (origFu->GetShell()->GetRegion() != brep->GetInfiniteRegion());
            const bool miniRev = (miniFu->GetShell()->GetRegion() != pMiniBrep->GetInfiniteRegion());
            if (origRev != miniRev)
                miniFaces[i]->FlipFaceOrientation();
        }
    }

    const bool ok = face_meshes_fast(pMiniBrep, o, out);
    delete pMiniBrep;
    return ok && out.size() == face_indices.size();
}

}  // namespace smlibpy

#ifdef SMLIBPY_PYTHON
#include "ext.h"

#include <pybind11/numpy.h>

namespace {

py::dict report_to_dict(const SmTessellationReport& report, const std::string& algorithm)
{
    py::dict result;
    result["failures"] = tessellation_failures_to_list(report.failures);
    result["lamina_edge_count"] = report.laminaEdges;
    result["spine_edge_count"] = report.spineEdges;
    result["input_manifold"] = bool(report.inputManifold);
    result["output_manifold"] = bool(report.outputManifold);
    result["has_mesh"] = bool(report.hasMesh);
    result["algorithm"] = algorithm;
    return result;
}

py::object tessellate_py(SmBrep* brep, double chord_height_tol, double curve_angle_tol_deg, double surface_angle_tol_deg,
                         double max_edge_length, double max_aspect_ratio, const std::string& algorithm,
                         bool allow_partial, bool return_failures, bool return_report)
{
    if (!brep)
        throw py::value_error("tessellate: no body");
    if (allow_partial && !return_failures && !return_report)
        throw py::value_error("allow_partial=True requires return_failures=True or return_report=True");
    smlibpy::TessellateOptions o;
    o.chord_height_tolerance = chord_height_tol;
    o.curve_angle_tolerance_deg = curve_angle_tol_deg;
    o.surface_angle_tolerance_deg = surface_angle_tol_deg;
    o.max_edge_length = max_edge_length;
    o.max_aspect_ratio = max_aspect_ratio;
    o.algorithm = algorithm;
    o.allow_partial = allow_partial;
    smlibpy::Tessellation t = smlibpy::without_gil([&] { return smlibpy::tessellate(brep, o); });
    if (t.status != SM_SUCCESS)
    {
        try
        {
            SmPyRaise(t.status, "tessellate", __FILE__, __LINE__);
        }
        catch (const std::runtime_error& error)
        {
            py::object type = py::module_::import("_omni_solid").attr("TessellationError");
            py::object exception = type(error.what());
            exception.attr("report") = report_to_dict(t.report, t.algorithm);
            exception.attr("failures") = exception.attr("report")["failures"];
            exception.attr("status") = t.status;
            exception.attr("status_name") = sm_status_name(t.status);
            PyErr_SetObject(type.ptr(), exception.ptr());
            throw py::error_already_set();
        }
    }
    py::object result = py::cast(t.mesh, py::return_value_policy::reference);
    if (return_report)
        return py::make_tuple(result, report_to_dict(t.report, t.algorithm));
    if (return_failures)
        return py::make_tuple(result, tessellation_failures_to_list(t.report.failures));
    return result;
}

}  // namespace

void bind_tessellate(py::module_ m)
{
    m.def("tessellate", &tessellate_py, py::return_value_policy::reference, py::arg("brep"), py::kw_only(),
          py::arg("chord_height_tolerance") = SmTessellationDefaults::kChordHeightTol,
          py::arg("curve_angle_tolerance_deg") = SmTessellationDefaults::kCurveAngleTolDeg,
          py::arg("surface_angle_tolerance_deg") = SmTessellationDefaults::kSurfaceAngleTolDeg,
          py::arg("max_edge_length") = SmTessellationDefaults::kMaxEdgeLength,
          py::arg("max_aspect_ratio") = SmTessellationDefaults::kMaxAspectRatio, py::arg("algorithm") = "auto",
          py::arg("allow_partial") = false, py::arg("return_failures") = false, py::arg("return_report") = false,
          "Tessellate a Brep into a PolyBrep like the top-level tessellate (same arguments, results and "
          "TessellationError), choosing how its faces are divided. algorithm: 'grid' is the kernel's own way, which "
          "cuts each face into a grid placed by its borders and leaves a face that is straight in one direction and "
          "twisted along it far coarser than the chord height; 'halving' halves the faces until each part is flat "
          "within the chord height (more facets, slower; no max_edge_length or max_aspect_ratio); 'auto' (default) "
          "halves a body with a face whose grid would be off by more than twice the chord height (see "
          "grid_deviation), or whose grid misses the surface of a free-form face by that much at one of its control "
          "points, unless a max edge length or aspect ratio is given, and takes the grid otherwise. On surfaces of "
          "revolution, edges whose middle is off the face by more than the chord height are split onto it. The "
          "report (return_report=True) names the algorithm used.");
    m.def("poly_face_indices", [](SmPolyBrep* poly, SmBrep* brep) {
        const std::vector<int32_t> out = smlibpy::without_gil([&] { return smlibpy::poly_face_indices(poly, brep); });
        return py::array_t<int32_t>(static_cast<py::ssize_t>(out.size()), out.data());
    }, py::arg("poly"), py::arg("brep"),
          "For each polygon of poly.to_numpy_arrays(), the index of the face of brep (in brep.get_faces() order) "
          "it was made from, -1 where it has none.");
    m.def("tessellation_algorithm", &smlibpy::tessellation_algorithm,
        py::arg("brep"), py::kw_only(), py::arg("chord_height_tolerance"),
        py::arg("surface_angle_tolerance_deg") = SmTessellationDefaults::kSurfaceAngleTolDeg,
        py::arg("max_edge_length") = SmTessellationDefaults::kMaxEdgeLength,
        py::arg("max_aspect_ratio") = SmTessellationDefaults::kMaxAspectRatio,
        "'halving' if tessellate(algorithm='auto') halves the faces of the Brep for these tolerances, 'grid' "
        "otherwise; tessellate can still halve after the grid, where the grid misses the surface of a free-form "
        "face (its report names the algorithm it used).");
    m.def("grid_deviation", &smlibpy::grid_deviation, py::arg("face"), py::kw_only(), py::arg("chord_height_tolerance"),
          py::arg("surface_angle_tolerance_deg") = SmTessellationDefaults::kSurfaceAngleTolDeg,
          py::arg("max_edge_length") = SmTessellationDefaults::kMaxEdgeLength,
          "Estimated distance between the facets of the kernel's grid and a face which is straight in one "
          "direction and twisted along it, for these tolerances (the largest steps they allow; the grid's own "
          "steps are usually between half of that and that). 0 for a face the grid divides both ways, a face that "
          "is not twisted, and a face of a surface that is straight both ways (the grid follows its diagonals).");
}
#endif  // SMLIBPY_PYTHON
