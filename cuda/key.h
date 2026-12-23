// SPDX-License-Identifier: BSD-3-Clause
#pragma once
HD int delta(int v){return (v>>1)^-(v&1);}
HD int actual(U word){return B((word>>16)+delta(word&255)*(word>>24?-1:1));}

struct Context{int y,u,l,n,ll,nn,ctx,phase,d,yl,yn,ul,un;};
struct Key{int row,bias;};
HD Key project(int id,const Context& a){
    int band=a.ctx/4;
    switch(id){
    case 0:return {0,0};
    case 1:return {a.y>>3,0};
    case 2:return {a.u,0};
    case 3:return {0,a.y};
    case 4:return {0,a.y+a.u};
    case 5:return {a.y>>3,a.y};
    case 6:return {band,-a.l};
    case 7:return {band,-a.n};
    case 8:return {band,2*a.ll-3*a.l};
    case 9:return {band,2*a.nn-3*a.n};
    case 10:return {band,-2*a.l+a.ll};
    case 11:return {band,-2*a.n+a.nn};
    case 12:return {0,2*a.u};
    case 13:return {0,-2*a.u};
    case 14:return {0,-a.u};
    case 15:return {0,a.u};
    case 16:return {a.u>>4,a.y};
    case 17:return {B(a.u+a.y)>>3,0};
    case 18:return {band,0};
    case 19:return {0,a.y-2*a.u};
    case 20:return {0,(a.y+B(a.y+a.u))>>1};
    case 21:return {(a.y>>5)*8+(a.u>>5),0};
    case 22:return {band*4+mn(3,mag(circ(a.l-a.n))/3),-a.l};
    case 23:return {band*4+mn(3,mag(circ(a.l-a.n))/3),-a.n};
    // Conditional affine forms in the current plane and already decoded planes.
    case 24:return {band*2+(a.phase&1),a.ll-2*a.l};
    case 25:return {band*2+(a.phase>>1),a.nn-2*a.n};
    case 26:return {band*4+a.phase,a.d-a.l-a.n};
    case 27:return {band*2+(a.phase&1),-a.l};
    case 28:return {band*2+(a.phase>>1),-a.n};
    case 29:return {band,-a.l+a.y-a.yl};
    case 30:return {band,-a.n+a.y-a.yn};
    case 31:return {band,-a.l+a.u-a.ul};
    case 32:return {band,-a.n+a.u-a.un};
    case 33:return {band,-a.l-a.u+a.ul};
    case 34:return {band,-a.n-a.u+a.un};
    case 35:return {band*2+(a.phase&1),a.ll-3*a.l+a.n};
    case 36:return {band*2+(a.phase>>1),a.nn-3*a.n+a.l};
    case 37:return {band,a.d-a.l-a.n};
    case 38:return {a.phase,0};
    case 39:return {a.phase,-a.u};
    case 40:return {band,-a.l+(circ(a.u-a.ul)>>1)};
    case 41:return {band,-a.n+(circ(a.u-a.un)>>1)};
    default:return {0,0};
    }
}
HD int rows(int id){
    switch(id){
    case 1:case 5:case 17:return 32;
    case 2:return 256;
    case 16:return 16;
    case 21:return 64;
    case 22:case 23:return 24;
    case 24:case 25:case 27:case 28:case 35:case 36:return 12;
    case 26:return 24;
    case 38:case 39:return 4;
    case 29:case 30:case 31:case 32:case 33:case 34:case 37:case 40:case 41:return 6;
    case 6:case 7:case 8:case 9:case 10:case 11:case 18:return 6;
    default:return 1;
    }
}
HD Context getContext(const U* s,int i,int c,int n,int w,int start){
    auto p=s+c*n+i;
    return {c?actual(s[i]):0,c==2?actual(s[n+i]):0,
            i%w?actual(p[-1]):0,i>=start+w?actual(p[-w]):0,
            i%w>1?actual(p[-2]):0,i>=start+w*2?actual(p[-w*2]):0,int((*p>>8)&255),
            (i%w&1)+2*(i/w&1),i%w&&i>=start+w?actual(p[-1-w]):0,
            c&&i%w?actual(s[i-1]):0,c&&i>=start+w?actual(s[i-w]):0,
            c==2&&i%w?actual(s[n+i-1]):0,c==2&&i>=start+w?actual(s[n+i-w]):0};
}
struct Stats{double obs[256]={},exp[256]={};};
