precision highp float;
uniform vec2 center;
uniform float scale;
uniform float openAmount;
uniform float paper;
uniform float inspect;
uniform float question;
uniform float transport;
uniform vec2 size;
varying vec2 vUv;
float bell(float v){return exp(-v*v);}
float noise(vec2 p) {
  vec3 x=fract(vec3(p.xyx)*vec3(.1031,.1030,.0973));
  x+=dot(x,x.yzx+33.33);
  return fract((x.x+x.y)*x.z);
}
void main(){
  vec2 d = (vUv-center) * size / (scale*size.y);
  vec3 col = vec3(244.,243.,236.)/255.;
  // The only shade outside the model is its soft studio contact shadow.
  float ground=mix(1.165,1.548,max(openAmount,inspect))-.22*question-.042*paper;
  float small=bell((d.y+ground)*15.)*bell(d.x*1.94);
  float broad=bell((d.y+ground)*7.)*bell(d.x*1.33);
  float contact=(.126*small+.083*broad)*(1.-transport);
  col*=1.-contact*(.98+.04*noise(gl_FragCoord.xy));
  gl_FragColor=vec4(col,1.);
}
