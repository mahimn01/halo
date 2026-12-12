attribute float aLayer;
attribute float aChange;

uniform float openAmount;
uniform float paper;
uniform float inspect;
uniform float question;
uniform float dose;
uniform float chosen;
uniform float transport;
uniform float trained;
varying vec3 p;
varying vec3 vN;
varying vec3 local;
varying vec4 slice;
varying float radial;
varying vec3 axis;
varying float focus;

void main() {
  vec3 n = normalize(normal);
  vec2 dir = normalize(n.xz + position.xz*0.000001);
  if (length(position.xz) > 0.00001) dir = normalize(position.xz);
  else dir = -normalize(n.xz);
  radial = length(position.xz);
  float h = (aLayer-16.5)/17.0;
  float d = aLayer-chosen;
  focus = (1.0-smoothstep(0.0,1.0,abs(d))) * inspect * (1.-question);
  float realChange = aChange*trained;
  float r = sqrt(1.0-h*h);
  float radius = mix(r,0.68+0.32*realChange, inspect);
  // Liquid level follows the measured model with the first k layers enabled.
  float edge=0.055*exp(-pow(abs(aLayer+0.5-dose),2.));
  radius = mix(radius,0.91+0.19*sqrt(max(0.,1.-h*h))+edge,question);
  radius = mix(radius,1.06,transport);
  float bore = radius * mix(0.18,0.634+0.020*realChange,transport);
  float y = h;
  y += sign(h)*(openAmount*0.409 + paper*0.20);
  y += h*inspect*0.31 + smoothstep(0.0,1.5,abs(d))*sign(d)*inspect*0.120;
  y = mix(y,h*1.12,question);
  y = mix(y,h*2.1,transport);
  float thick = mix(0.0167,0.0130,inspect) + 0.005*focus + 0.006*question;
  local = vec3(dir.x*mix(bore,radius,radial),y+position.y*thick,dir.y*mix(bore,radius,radial));
  p = (modelMatrix*vec4(local,1.)).xyz;
  vN = mat3(modelMatrix)*normal;
  axis = mat3(modelMatrix)*vec3(0.,1.,0.);
  slice = vec4(h,position.y,realChange,aLayer);
  gl_Position = projectionMatrix * viewMatrix * vec4(p,1.0);
}
