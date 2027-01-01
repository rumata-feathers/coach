'use strict';
// Draws the map as liquid: blobs and the links between them melt into each other.
// It knows nothing about careers. Nodes are {x, y, r, shape, colour, ring} and links
// are {a, b, w}; the page decides what they mean (docs/atlas.md).
window.Liquid = (() => {
  const MAX_NODES = 48, MAX_LINKS = 72;
  const SHADER = `precision highp float;uniform vec2 S;uniform float T;uniform vec4 N[${MAX_NODES}];uniform vec4 C[${MAX_NODES}];uniform float K[${MAX_NODES}];uniform vec4 L[${MAX_LINKS}];uniform float Q[${MAX_LINKS}];uniform vec3 I;uniform vec3 G;
float sm(float a,float b,float k){float h=max(k-abs(a-b),0.)/k;return min(a,b)-h*h*k*.25;}
void main(){vec2 p=vec2(gl_FragCoord.x,S.y-gl_FragCoord.y);float D=1e5,B=1e5;vec3 col=vec3(0.);float w=0.;float st=0.;vec2 q=vec2(0.);float R=1.;
for(int i=0;i<${MAX_LINKS};i++){if(Q[i]<=0.)continue;vec2 a=L[i].xy,b=L[i].zw-a,c=p-a;float h=clamp(dot(c,b)/max(dot(b,b),1.),0.,1.);float d=length(c-b*h)-Q[i]*(.55+1.1*pow(abs(h-.5)*2.,3.));
D=min(D,d);float e=exp(-clamp(d*.16,-6.,20.))*.6;col+=mix(I,G,.0)*e;w+=e;}
for(int i=0;i<${MAX_NODES};i++){float r=N[i].z;if(r<=0.5)continue;vec2 c=p-N[i].xy;float d;
if(N[i].w<.5){float a=atan(c.y,c.x),s=float(i)*1.7;d=length(c)-r*(1.+.055*sin(3.*a+T*.9+s)+.035*sin(5.*a-T*.7+s));}
else if(N[i].w<1.5){d=length(c*vec2(1.+.018*sin(T+float(i)),1.-.018*sin(T+float(i))))-r;}
else{vec2 z=abs(c)-vec2(r*1.25,r*.74)+r*.56;d=length(max(z,0.))+min(max(z.x,z.y),0.)-r*.56;}
D=sm(D,d,r*.42);float e=exp(-clamp(d*.16,-30.,20.));col+=C[i].rgb*e;w+=e;if(d<B){B=d;st=K[i];q=c;R=r;}}
if(D>2.){gl_FragColor=vec4(0.);return;}
col/=max(w,1e-6);float a=smoothstep(.8,-.8,D);
if(B<1.&&st>.5&&st<1.5){float g=smoothstep(1.4,.2,abs(B+R*.13)-R*.016);col=mix(col,I,g*.55);}
if(st>1.5&&B<2.){float an=atan(q.y,q.x);float o=smoothstep(1.,.0,abs(B+1.6)-1.)*step(.0,sin(an*16.));col=mix(G,I,o*.55);}
else{float t=clamp(-B/R,0.,1.);vec2 n=normalize(q+.001)*(1.-sqrt(t));float l=dot(n,normalize(vec2(-.5,-.8)));col+=.13*l*smoothstep(0.,-3.,B);
float s=length(q/R-vec2(-.34,-.52));col+=.20*smoothstep(.30,.0,s)*step(B,0.)*(st<.5?1.:.6);}
gl_FragColor=vec4(clamp(col,0.,1.)*a,a);}`;

  function create(canvas) {
    const gl = canvas.getContext('webgl', { premultipliedAlpha: true, antialias: false });
    if (!gl) return { draw() {}, ok: false };
    const program = gl.createProgram();
    const add = (type, source) => {
      const shader = gl.createShader(type);
      gl.shaderSource(shader, source);
      gl.compileShader(shader);
      gl.attachShader(program, shader);
    };
    add(gl.VERTEX_SHADER, 'attribute vec2 a;void main(){gl_Position=vec4(a,0.,1.);}');
    add(gl.FRAGMENT_SHADER, SHADER);
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) return { draw() {}, ok: false };
    gl.useProgram(program);
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
    const corner = gl.getAttribLocation(program, 'a');
    gl.enableVertexAttribArray(corner);
    gl.vertexAttribPointer(corner, 2, gl.FLOAT, false, 0, 0);
    const at = Object.fromEntries([...'STNCKLQIG'].map(k => [k, gl.getUniformLocation(program, k)]));
    const nodesAt = new Float32Array(MAX_NODES * 4), colours = new Float32Array(MAX_NODES * 4);
    const rings = new Float32Array(MAX_NODES), linksAt = new Float32Array(MAX_LINKS * 4), widths = new Float32Array(MAX_LINKS);

    return {
      ok: true,
      draw(nodes, links, { time, dpr, ink, ground }) {
        for (const a of [nodesAt, colours, rings, linksAt, widths]) a.fill(0);
        nodes.slice(0, MAX_NODES).forEach((n, i) => {
          nodesAt.set([n.x * dpr, n.y * dpr, n.r * dpr, n.shape], i * 4);
          colours.set([...n.colour, 1], i * 4);
          rings[i] = n.ring;
        });
        links.slice(0, MAX_LINKS).forEach((l, i) => {
          linksAt.set([l.a.x * dpr, l.a.y * dpr, l.b.x * dpr, l.b.y * dpr], i * 4);
          widths[i] = l.w < 0.25 ? 0 : l.w * dpr;
        });
        gl.viewport(0, 0, canvas.width, canvas.height);
        gl.clearColor(0, 0, 0, 0);
        gl.clear(gl.COLOR_BUFFER_BIT);
        gl.uniform2f(at.S, canvas.width, canvas.height);
        gl.uniform1f(at.T, time);
        gl.uniform4fv(at.N, nodesAt);
        gl.uniform4fv(at.C, colours);
        gl.uniform1fv(at.K, rings);
        gl.uniform4fv(at.L, linksAt);
        gl.uniform1fv(at.Q, widths);
        gl.uniform3fv(at.I, ink);
        gl.uniform3fv(at.G, ground);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
      },
    };
  }
  return { create, MAX_NODES, MAX_LINKS };
})();
