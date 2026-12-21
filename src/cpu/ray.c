#include "export.h"

#include <stdbool.h>
#include <math.h>

typedef struct {
    double x;
    double y;
    double z;
} vec3;

typedef struct {
    double x;
    double y;
} vec2;

static inline double dot(vec3 a, vec3 b){
    return a.x * b.x + a.y * b.y + a.z * b.z; 
}

static inline vec3 sub(vec3 a, vec3 b){
    return (vec3){
        a.x - b.x, 
        a.y - b.y, 
        a.z - b.z
    };
}

static inline double edge_function(vec2 vert1, vec2 vert2, vec2 point){
    return (vert2.x - vert1.x) * (point.y - vert1.y) - (vert2.y - vert1.y) * (point.x - vert1.x);
}

static inline double winding_function(vec2 v0, vec2 v1, vec2 v2){
    return edge_function(v0, v1, v2);
}

static inline int edge_side(vec2 a, vec2 b, vec2 p){
    bool forward = (a.x < b.x) || (a.x == b.x && a.y < b.y);
    vec2 lo = forward ? a : b;
    vec2 hi = forward ? b : a;
    double c = edge_function(lo, hi, p);
    int s = (c >= 0.0) ? 1 : -1;
    return forward ? s : -s;
}

static inline bool rasterize(vec3 v0, vec3 v1, vec3 v2, vec3 p, vec3 d){
    vec2 v02, v12, v22, p2;
    if(fabs(d.x) >= fabs(d.y) && fabs(d.x) >= fabs(d.z)){
        v02.x = v0.z;
        v02.y = v0.y;
        v12.x = v1.z;
        v12.y = v1.y;
        v22.x = v2.z;
        v22.y = v2.y;
        p2.x = p.z;
        p2.y = p.y;
    }else if(fabs(d.y) >= fabs(d.z)){
        v02.x = v0.x;
        v02.y = v0.z;
        v12.x = v1.x;
        v12.y = v1.z;
        v22.x = v2.x;
        v22.y = v2.z;
        p2.x = p.x;
        p2.y = p.z;
    }else{
        v02.x = v0.x;
        v02.y = v0.y;
        v12.x = v1.x;
        v12.y = v1.y;
        v22.x = v2.x;
        v22.y = v2.y;
        p2.x = p.x;
        p2.y = p.y;
    }

    double area = winding_function(v02, v12, v22);

    if(area == 0.0)return false;

    int sign = area > 0.0 ? 1 : -1;
    return edge_side(v02, v12, p2) == sign && edge_side(v12, v22, p2) == sign && edge_side(v22, v02, p2) == sign;
}

static inline vec3 calculate_normal(vec3 a, vec3 b, vec3 c){
    vec3 ab = {
        b.x - a.x,
        b.y - a.y,
        b.z - a.z
    };

    vec3 ac = {
        c.x - a.x,
        c.y - a.y,
        c.z - a.z
    };

    vec3 normal = {
        ab.y * ac.z - ab.z * ac.y,
        ab.z * ac.x - ab.x * ac.z,
        ab.x * ac.y - ab.y * ac.x
    };

    double length = sqrt(
        normal.x * normal.x +
        normal.y * normal.y +
        normal.z * normal.z
    );

    if(length == 0.0)return (vec3){0, 0, 0};

    return (vec3){
        normal.x / length,
        normal.y / length,
        normal.z / length
    };
}

EXPORT double plane(
    double ox, 
    double oy, 
    double oz, 
    double dx, 
    double dy, 
    double dz, 
    double v0x, 
    double v0y, 
    double v0z, 
    double v1x, 
    double v1y, 
    double v1z, 
    double v2x, 
    double v2y, 
    double v2z
){
    vec3 o = {
        ox, 
        oy, 
        oz
    };

    vec3 d = {
        dx, 
        dy, 
        dz, 
    };

    vec3 v0 = {
        v0x, 
        v0y, 
        v0z, 
    };

    vec3 v1 = {
        v1x, 
        v1y, 
        v1z, 
    };

    vec3 v2 = {
        v2x,
        v2y,
        v2z
    };

    vec3 n = calculate_normal(v0, v1, v2);

    if(fabs(dot(d, n)) < 1e-12f)return -1.0;

    double t = dot(sub(v0, o), n) / dot(d, n);

    if(t < 0.0)return -1.0;

    vec3 p = {
        o.x + d.x * t, 
        o.y + d.y * t, 
        o.z + d.z * t, 
    };

    if(!rasterize(v0, v1, v2, p, d))return -1.0;

    return t;
}