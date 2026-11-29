#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
#include <vector>

namespace kernos {

struct Vec2 {
  double x;
  double y;
};

// Fast O(N log N) 2D polygon-with-holes ear-clipping triangulator with Z-order spatial indexing.
// Outer ring is expected CCW (positive signed area), hole rings CW (negative signed area).
// Input rings are automatically normalized to CCW outer / CW holes; output triangles are CCW
// (3 indices per triangle into the concatenated flattened vertex list of all rings).
class Earcut2D {
 public:
  std::vector<uint32_t> indices;

  void run(const std::vector<std::vector<Vec2>>& rings) {
    indices.clear();
    if (rings.empty() || rings[0].size() < 3) return;

    size_t totalVerts = 0;
    for (const auto& r : rings) totalVerts += r.size();
    nodes_.clear();
    indices.reserve((totalVerts + rings.size() * 2) * 3);

    // Build outer ring (CCW -> clockwise = false)
    Node* outerNode = linkedList(rings[0], 0, false);
    if (!outerNode || outerNode->next == outerNode->prev) return;

    size_t offset = rings[0].size();
    if (rings.size() > 1) {
      outerNode = eliminateHoles(rings, outerNode, offset);
    }

    double minX = 0, minY = 0, invSize = 0;
    bool hashing = totalVerts > 80;
    if (hashing) {
      double maxX = -std::numeric_limits<double>::infinity();
      double maxY = -std::numeric_limits<double>::infinity();
      minX = std::numeric_limits<double>::infinity();
      minY = std::numeric_limits<double>::infinity();
      for (const auto& p : rings[0]) {
        if (p.x < minX) minX = p.x;
        if (p.y < minY) minY = p.y;
        if (p.x > maxX) maxX = p.x;
        if (p.y > maxY) maxY = p.y;
      }
      invSize = std::max(maxX - minX, maxY - minY);
      invSize = invSize != 0.0 ? 32767.0 / invSize : 0.0;
    }

    earcutLinked(outerNode, minX, minY, invSize, 0);
  }

 private:
  struct Node {
    uint32_t i;
    double x;
    double y;
    Node* prev = nullptr;
    Node* next = nullptr;
    int32_t z = 0;
    Node* prevZ = nullptr;
    Node* nextZ = nullptr;
    bool steiner = false;
  };

  std::deque<Node> nodes_;

  Node* allocNode(uint32_t i, double x, double y) {
    nodes_.push_back(Node{i, x, y});
    return &nodes_.back();
  }

  static double area(const Node* p, const Node* q, const Node* r) {
    return (q->y - p->y) * (r->x - q->x) - (q->x - p->x) * (r->y - q->y);
  }

  // Note: area(p, q, r) < 0 means CCW turn in standard math coordinates (+x right, +y up).
  static bool equals(const Node* p1, const Node* p2) {
    return p1->x == p2->x && p1->y == p2->y;
  }

  static double signedAreaRing(const std::vector<Vec2>& ring) {
    double sum = 0.0;
    const size_t n = ring.size();
    for (size_t i = 0, j = n - 1; i < n; j = i++) {
      sum += (ring[j].x - ring[i].x) * (ring[i].y + ring[j].y);
    }
    return sum;
  }

  Node* insertNode(uint32_t i, double x, double y, Node* last) {
    Node* p = allocNode(i, x, y);
    if (!last) {
      p->prev = p;
      p->next = p;
    } else {
      p->next = last->next;
      p->prev = last;
      last->next->prev = p;
      last->next = p;
    }
    return p;
  }

  static void removeNode(Node* p) {
    p->next->prev = p->prev;
    p->prev->next = p->next;
    if (p->prevZ) p->prevZ->nextZ = p->nextZ;
    if (p->nextZ) p->nextZ->prevZ = p->prevZ;
  }

  // clockwise == false => CCW (signedAreaRing > 0); clockwise == true => CW (signedAreaRing < 0).
  Node* linkedList(const std::vector<Vec2>& ring, size_t startIdx, bool clockwise) {
    Node* last = nullptr;
    const size_t n = ring.size();
    if (n == 0) return nullptr;
    if (clockwise == (signedAreaRing(ring) < 0.0)) {
      for (size_t i = 0; i < n; ++i) {
        last = insertNode(static_cast<uint32_t>(startIdx + i), ring[i].x, ring[i].y, last);
      }
    } else {
      for (size_t i = n; i-- > 0;) {
        last = insertNode(static_cast<uint32_t>(startIdx + i), ring[i].x, ring[i].y, last);
      }
    }
    if (last && equals(last, last->next)) {
      removeNode(last);
      last = last->next;
    }
    return last;
  }

  static Node* filterPoints(Node* start, Node* end = nullptr) {
    if (!start) return start;
    if (!end) end = start;
    Node* p = start;
    bool again;
    do {
      again = false;
      if (!p->steiner && (equals(p, p->next) || area(p->prev, p, p->next) == 0.0)) {
        removeNode(p);
        p = end = p->prev;
        if (p == p->next) break;
        again = true;
      } else {
        p = p->next;
      }
    } while (again || p != end);
    return end;
  }

  static Node* getLeftmost(Node* start) {
    Node* p = start;
    Node* leftmost = start;
    do {
      if (p->x < leftmost->x || (p->x == leftmost->x && p->y < leftmost->y)) {
        leftmost = p;
      }
      p = p->next;
    } while (p != start);
    return leftmost;
  }

  static bool pointInTriangle(double ax, double ay, double bx, double by, double cx, double cy, double px, double py) {
    return (cx - px) * (ay - py) >= (ax - px) * (cy - py) &&
           (ax - px) * (by - py) >= (bx - px) * (ay - py) &&
           (bx - px) * (cy - py) >= (cx - px) * (by - py);
  }

  static bool pointInTriangleExceptFirst(
      double ax, double ay, double bx, double by, double cx, double cy, double px, double py) {
    return !(ax == px && ay == py) && pointInTriangle(ax, ay, bx, by, cx, cy, px, py);
  }

  static bool sectorContainsSector(const Node* m, const Node* p) {
    return area(m->prev, m, p->prev) < 0.0 && area(p->next, m, m->next) < 0.0;
  }

  Node* splitPolygon(Node* a, Node* b) {
    Node* a2 = allocNode(a->i, a->x, a->y);
    Node* b2 = allocNode(b->i, b->x, b->y);
    Node* an = a->next;
    Node* bp = b->prev;

    a->next = b;
    b->prev = a;

    a2->next = an;
    an->prev = a2;

    b2->next = a2;
    a2->prev = b2;

    bp->next = b2;
    b2->prev = bp;

    return b2;
  }

  Node* findHoleBridge(Node* hole, Node* outerNode) {
    Node* p = outerNode;
    double hx = hole->x;
    double hy = hole->y;
    double qx = -std::numeric_limits<double>::infinity();
    Node* m = nullptr;

    if (equals(hole, p)) return p;
    do {
      if (equals(hole, p->next)) return p->next;
      if (hy <= p->y && hy >= p->next->y && p->next->y != p->y) {
        double x = p->x + (hy - p->y) * (p->next->x - p->x) / (p->next->y - p->y);
        if (x <= hx && x > qx) {
          qx = x;
          m = p->x < p->next->x ? p : p->next;
          if (x == hx) return m;
        }
      }
      p = p->next;
    } while (p != outerNode);

    if (!m) return nullptr;

    const Node* stop = m;
    double mx = m->x;
    double my = m->y;
    double tanMin = std::numeric_limits<double>::infinity();

    p = m;
    do {
      if (hx >= p->x && p->x >= mx && hx != p->x &&
          pointInTriangle(hy < my ? hx : qx, hy, mx, my, hy < my ? qx : hx, hy, p->x, p->y)) {
        double tan = std::abs(hy - p->y) / (hx - p->x);
        if (locallyInside(p, hole) &&
            (tan < tanMin || (tan == tanMin && (p->x > m->x || sectorContainsSector(m, p))))) {
          m = p;
          tanMin = tan;
        }
      }
      p = p->next;
    } while (p != stop);

    return m;
  }

  Node* eliminateHole(Node* hole, Node* outerNode) {
    Node* bridge = findHoleBridge(hole, outerNode);
    if (!bridge) return outerNode;
    Node* bridgeReverse = splitPolygon(bridge, hole);
    filterPoints(bridgeReverse, bridgeReverse->next);
    return filterPoints(bridge, bridge->next);
  }

  Node* eliminateHoles(const std::vector<std::vector<Vec2>>& rings, Node* outerNode, size_t offset) {
    std::vector<Node*> queue;
    queue.reserve(rings.size() - 1);
    for (size_t i = 1; i < rings.size(); ++i) {
      Node* list = linkedList(rings[i], offset, true);
      offset += rings[i].size();
      if (!list) continue;
      if (list == list->next) list->steiner = true;
      queue.push_back(getLeftmost(list));
    }
    std::sort(queue.begin(), queue.end(), [](const Node* a, const Node* b) {
      if (a->x != b->x) return a->x < b->x;
      if (a->y != b->y) return a->y < b->y;
      double aSlope = (a->next->y - a->y) / (a->next->x - a->x);
      double bSlope = (b->next->y - b->y) / (b->next->x - b->x);
      return aSlope < bSlope;
    });
    for (Node* hole : queue) {
      outerNode = eliminateHole(hole, outerNode);
    }
    return outerNode;
  }

  static int32_t zOrder(double x0, double y0, double minX, double minY, double invSize) {
    int32_t x = static_cast<int32_t>((x0 - minX) * invSize);
    int32_t y = static_cast<int32_t>((y0 - minY) * invSize);
    x = (x | (x << 8)) & 0x00FF00FF;
    x = (x | (x << 4)) & 0x0F0F0F0F;
    x = (x | (x << 2)) & 0x33333333;
    x = (x | (x << 1)) & 0x55555555;
    y = (y | (y << 8)) & 0x00FF00FF;
    y = (y | (y << 4)) & 0x0F0F0F0F;
    y = (y | (y << 2)) & 0x33333333;
    y = (y | (y << 1)) & 0x55555555;
    return x | (y << 1);
  }

  static Node* sortLinked(Node* list) {
    Node* p;
    Node* q;
    Node* e;
    Node* tail;
    int inSize = 1;
    int numMerges, pSize, qSize;
    do {
      p = list;
      list = nullptr;
      tail = nullptr;
      numMerges = 0;
      while (p) {
        numMerges++;
        q = p;
        pSize = 0;
        for (int i = 0; i < inSize; i++) {
          pSize++;
          q = q->nextZ;
          if (!q) break;
        }
        qSize = inSize;
        while (pSize > 0 || (qSize > 0 && q)) {
          if (pSize != 0 && (qSize == 0 || !q || p->z <= q->z)) {
            e = p;
            p = p->nextZ;
            pSize--;
          } else {
            e = q;
            q = q->nextZ;
            qSize--;
          }
          if (tail) tail->nextZ = e;
          else list = e;
          e->prevZ = tail;
          tail = e;
        }
        p = q;
      }
      tail->nextZ = nullptr;
      inSize *= 2;
    } while (numMerges > 1);
    return list;
  }

  static void indexCurve(Node* start, double minX, double minY, double invSize) {
    Node* p = start;
    do {
      if (p->z == 0) p->z = zOrder(p->x, p->y, minX, minY, invSize);
      p->prevZ = p->prev;
      p->nextZ = p->next;
      p = p->next;
    } while (p != start);
    p->prevZ->nextZ = nullptr;
    p->prevZ = nullptr;
    sortLinked(p);
  }

  static bool isEar(Node* ear) {
    const Node* a = ear->prev;
    const Node* b = ear;
    const Node* c = ear->next;
    if (area(a, b, c) >= 0.0) return false;
    const double ax = a->x, bx = b->x, cx = c->x;
    const double ay = a->y, by = b->y, cy = c->y;
    const double x0 = std::min({ax, bx, cx});
    const double y0 = std::min({ay, by, cy});
    const double x1 = std::max({ax, bx, cx});
    const double y1 = std::max({ay, by, cy});
    Node* p = c->next;
    while (p != a) {
      if (p->x >= x0 && p->x <= x1 && p->y >= y0 && p->y <= y1 &&
          pointInTriangleExceptFirst(ax, ay, bx, by, cx, cy, p->x, p->y) &&
          area(p->prev, p, p->next) >= 0.0) {
        return false;
      }
      p = p->next;
    }
    return true;
  }

  static bool isEarHashed(Node* ear, double minX, double minY, double invSize) {
    const Node* a = ear->prev;
    const Node* b = ear;
    const Node* c = ear->next;
    if (area(a, b, c) >= 0.0) return false;
    const double ax = a->x, bx = b->x, cx = c->x;
    const double ay = a->y, by = b->y, cy = c->y;
    const double x0 = std::min({ax, bx, cx});
    const double y0 = std::min({ay, by, cy});
    const double x1 = std::max({ax, bx, cx});
    const double y1 = std::max({ay, by, cy});
    const int32_t minZ = zOrder(x0, y0, minX, minY, invSize);
    const int32_t maxZ = zOrder(x1, y1, minX, minY, invSize);
    Node* p = ear->prevZ;
    Node* n = ear->nextZ;
    while (p && p->z >= minZ && n && n->z <= maxZ) {
      if (p->x >= x0 && p->x <= x1 && p->y >= y0 && p->y <= y1 && p != a && p != c &&
          pointInTriangleExceptFirst(ax, ay, bx, by, cx, cy, p->x, p->y) &&
          area(p->prev, p, p->next) >= 0.0) {
        return false;
      }
      p = p->prevZ;
      if (n->x >= x0 && n->x <= x1 && n->y >= y0 && n->y <= y1 && n != a && n != c &&
          pointInTriangleExceptFirst(ax, ay, bx, by, cx, cy, n->x, n->y) &&
          area(n->prev, n, n->next) >= 0.0) {
        return false;
      }
      n = n->nextZ;
    }
    while (p && p->z >= minZ) {
      if (p->x >= x0 && p->x <= x1 && p->y >= y0 && p->y <= y1 && p != a && p != c &&
          pointInTriangleExceptFirst(ax, ay, bx, by, cx, cy, p->x, p->y) &&
          area(p->prev, p, p->next) >= 0.0) {
        return false;
      }
      p = p->prevZ;
    }
    while (n && n->z <= maxZ) {
      if (n->x >= x0 && n->x <= x1 && n->y >= y0 && n->y <= y1 && n != a && n != c &&
          pointInTriangleExceptFirst(ax, ay, bx, by, cx, cy, n->x, n->y) &&
          area(n->prev, n, n->next) >= 0.0) {
        return false;
      }
      n = n->nextZ;
    }
    return true;
  }

  static int sign(double num) { return num > 0.0 ? 1 : (num < 0.0 ? -1 : 0); }

  static bool onSegment(const Node* p, const Node* q, const Node* r) {
    return q->x <= std::max(p->x, r->x) && q->x >= std::min(p->x, r->x) &&
           q->y <= std::max(p->y, r->y) && q->y >= std::min(p->y, r->y);
  }

  static bool intersects(const Node* p1, const Node* q1, const Node* p2, const Node* q2) {
    int o1 = sign(area(p1, q1, p2));
    int o2 = sign(area(p1, q1, q2));
    int o3 = sign(area(p2, q2, p1));
    int o4 = sign(area(p2, q2, q1));
    if (o1 != o2 && o3 != o4) return true;
    if (o1 == 0 && onSegment(p1, p2, q1)) return true;
    if (o2 == 0 && onSegment(p1, q2, q1)) return true;
    if (o3 == 0 && onSegment(p2, p1, q2)) return true;
    if (o4 == 0 && onSegment(p2, q1, q2)) return true;
    return false;
  }

  static bool intersectsPolygon(const Node* a, const Node* b) {
    const Node* p = a;
    do {
      if (p->i != a->i && p->next->i != a->i && p->i != b->i && p->next->i != b->i &&
          intersects(p, p->next, a, b)) {
        return true;
      }
      p = p->next;
    } while (p != a);
    return false;
  }

  static bool locallyInside(const Node* a, const Node* b) {
    return area(a->prev, a, a->next) < 0.0
               ? area(a, b, a->next) >= 0.0 && area(a, a->prev, b) >= 0.0
               : area(a, b, a->prev) < 0.0 || area(a, a->next, b) < 0.0;
  }

  static bool middleInside(const Node* a, const Node* b) {
    const Node* p = a;
    bool inside = false;
    double px = (a->x + b->x) * 0.5;
    double py = (a->y + b->y) * 0.5;
    do {
      if (((p->y > py) != (p->next->y > py)) && p->next->y != p->y &&
          (px < (p->next->x - p->x) * (py - p->y) / (p->next->y - p->y) + p->x)) {
        inside = !inside;
      }
      p = p->next;
    } while (p != a);
    return inside;
  }

  static bool isValidDiagonal(const Node* a, const Node* b) {
    return a->next->i != b->i && a->prev->i != b->i && !intersectsPolygon(a, b) &&
           ((locallyInside(a, b) && locallyInside(b, a) && middleInside(a, b) &&
             (area(a->prev, a, b->prev) != 0.0 || area(a, b->prev, b) != 0.0)) ||
            (equals(a, b) && area(a->prev, a, a->next) > 0.0 && area(b->prev, b, b->next) > 0.0));
  }

  Node* cureLocalIntersections(Node* start) {
    Node* p = start;
    do {
      Node* a = p->prev;
      Node* b = p->next->next;
      if (!equals(a, b) && intersects(a, p, p->next, b) && locallyInside(a, b) && locallyInside(b, a)) {
        indices.push_back(a->i);
        indices.push_back(p->i);
        indices.push_back(b->i);
        removeNode(p);
        removeNode(p->next);
        p = start = b;
      }
      p = p->next;
    } while (p != start);
    return filterPoints(p);
  }

  void splitEarcut(Node* start, double minX, double minY, double invSize) {
    Node* a = start;
    do {
      Node* b = a->next->next;
      while (b != a->prev) {
        if (a->i != b->i && isValidDiagonal(a, b)) {
          Node* c = splitPolygon(a, b);
          a = filterPoints(a, a->next);
          c = filterPoints(c, c->next);
          earcutLinked(a, minX, minY, invSize, 0);
          earcutLinked(c, minX, minY, invSize, 0);
          return;
        }
        b = b->next;
      }
      a = a->next;
    } while (a != start);
  }

  void earcutLinked(Node* ear, double minX, double minY, double invSize, int pass) {
    if (!ear) return;
    if (!pass && invSize != 0.0) indexCurve(ear, minX, minY, invSize);

    Node* stop = ear;
    while (ear->prev != ear->next) {
      Node* prev = ear->prev;
      Node* next = ear->next;

      if (invSize != 0.0 ? isEarHashed(ear, minX, minY, invSize) : isEar(ear)) {
        // Output CCW triangle (prev, ear, next) since area(prev, ear, next) < 0 in +x right, +y up
        indices.push_back(prev->i);
        indices.push_back(ear->i);
        indices.push_back(next->i);

        removeNode(ear);
        ear = next->next;
        stop = next->next;
        continue;
      }

      ear = next;
      if (ear == stop) {
        if (!pass) {
          earcutLinked(filterPoints(ear), minX, minY, invSize, 1);
        } else if (pass == 1) {
          ear = cureLocalIntersections(filterPoints(ear));
          earcutLinked(ear, minX, minY, invSize, 2);
        } else if (pass == 2) {
          splitEarcut(ear, minX, minY, invSize);
        }
        break;
      }
    }
  }
};

}  // namespace kernos
