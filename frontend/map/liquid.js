'use strict';
// Draws the map as liquid: blobs and the links between them melt into each other.
// It knows nothing about careers. Nodes are {x, y, r, shape, phase, colour, open} (shape 0 a
// slow drop, 1 round, 2 wide; phase 0..1 its own place in time; open 1 draws an outline) and links
// are {a, b, w}; melt is how readily they run together. The page decides what they mean (docs/atlas.md).
window.Liquid = (() => {
  const MAX_NODES = 64, MAX_LINKS = 72;
  const SHADER = `precision highp float;uniform vec2 S;uniform float T;uniform vec4 N[${MAX_NODES}];uniform vec4 C[${MAX_NODES}];uniform vec4 L[${MAX_LINKS}];uniform float Q[${MAX_LINKS}];uniform float M;uniform float U;uniform vec3 I;uniform vec3 G;
float sm(float a,float b,float k){float h=max(k-abs(a-b),0.)/k;return min(a,b)-h*h*k*.25;}
void main(){vec2 p=vec2(gl_FragCoord.x,S.y-gl_FragCoord.y);float D=1e5;vec3 col=vec3(0.);float w=0.,open=0.,light=0.;
for(int i=0;i<${MAX_LINKS};i++){if(Q[i]<=0.)continue;vec2 a=L[i].xy,b=L[i].zw-a,c=p-a;float h=clamp(dot(c,b)/max(dot(b,b),1.),0.,1.);float d=length(c-b*h)-Q[i]*(.55+1.1*pow(abs(h-.5)*2.,3.));
D=min(D,d);float e=exp(-clamp(d*.16,-6.,20.))*.6;col+=I*e;w+=e;}
for(int i=0;i<${MAX_NODES};i++){float r=N[i].z;if(r<=0.5)continue;vec2 c=p-N[i].xy;float kind=floor(N[i].w),s=fract(N[i].w)*12.6,d;
if(kind<.5){float a=atan(c.y,c.x);d=length(c)-r*(1.+.028*sin(2.*a+T*.5+s)+.02*sin(3.*a-T*.4+s));}
else if(kind<1.5){d=length(c)-r;}
else{vec2 z=abs(c)-vec2(r*1.25,r*.74)+r*.62;d=length(max(z,0.))+min(max(z.x,z.y),0.)-r*.62;}
D=sm(D,d,r*M);
// Colour and light are shared out by depth, so two blobs that touch have no seam between them.
float e=exp(-clamp(d/r*9.,-20.,20.));col+=C[i].rgb*e;open+=C[i].w*e;w+=e;
float t=clamp(-d/r,0.,1.);light+=e*(.11*dot(c/max(length(c),1.)*(1.-sqrt(t)),normalize(vec2(-.5,-.8)))+.14*smoothstep(.34,.0,length(c/r-vec2(-.34,-.5)))*(1.-C[i].w));}
if(D>2.){gl_FragColor=vec4(0.);return;}
w=max(w,1e-9);col=col/w+light/w;open/=w;
col=mix(col,mix(G,I,.55),open*smoothstep(1.1,.3,abs(D+1.6*U)/U));
float a=smoothstep(.8,-.8,D);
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
    const at = Object.fromEntries([...'STNCMULQIG'].map(k => [k, gl.getUniformLocation(program, k)]));
    const nodesAt = new Float32Array(MAX_NODES * 4), colours = new Float32Array(MAX_NODES * 4);
    const linksAt = new Float32Array(MAX_LINKS * 4), widths = new Float32Array(MAX_LINKS);

    return {
      ok: true,
      draw(nodes, links, { time, dpr, ink, ground, melt = 0.42 }) {
        for (const a of [nodesAt, colours, linksAt, widths]) a.fill(0);
        nodes.slice(0, MAX_NODES).forEach((n, i) => {
          nodesAt.set([n.x * dpr, n.y * dpr, n.r * dpr, n.shape + (n.phase || 0) * 0.99], i * 4);
          colours.set([...n.colour, n.open], i * 4);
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
        gl.uniform1f(at.M, melt);
        gl.uniform1f(at.U, dpr);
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
