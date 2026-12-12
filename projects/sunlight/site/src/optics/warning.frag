precision highp float;
varying vec3 face;
varying vec3 vN;
float bell(float x) {return exp(-x*x);}
void main() {
  vec3 n=normalize(vN);
  vec3 c=normalize(face);
  vec3 r=reflect(vec3(0.,0.,-1.),n);
  float light=max(0.,dot(n,normalize(vec3(-.65,.59,.49))));
  float rim=pow(1.-clamp(n.z,0.,1.),3.3);
  float strip=bell((r.x+.62)*4.)*smoothstep(-.18,.3,r.y);
  float top=bell((r.y-.92)*13.)*bell(r.x*1.32);
  float bounce=(bell((r.y+.945)*6.)+bell((r.y-.957)*10.)*.32)*.19;
  vec3 col=vec3(.061,.057,.054)+vec3(.22,.216,.20)*light*light;
  col+=.10*strip+.094*rim+.115*top;
  col+=vec3(1.,.30,.086)*(bounce+.21*(1.-smoothstep(.09,.95,n.z)));
  col*=1.-.5*smoothstep(.59,.98,abs(n.y));
  vec2 v=c.xy;
  float bar=max(abs(v.x)-(.108+.047*v.y),abs(v.y-.196)-.341);
  float dotMark=length(v-vec2(0.,-.409))-.134;
  float glyph=min(bar,dotMark);
  float aa=max(.001,fwidth(glyph));
  float paint=(1.-smoothstep(-aa,aa,glyph))*step(.01,c.z);
  col=mix(col,vec3(.98,.968,.91)*(.88+.12*light),paint);
  gl_FragColor=vec4(col,1.);
}
