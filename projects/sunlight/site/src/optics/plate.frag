precision highp float;
uniform float openAmount;
uniform float inspect;
uniform float question;
uniform float dose;
uniform float transport;
uniform float trained;
varying vec3 p;
varying vec3 vN;
varying vec3 local;
varying vec4 slice;
varying float radial;
varying vec3 axis;
varying float focus;

float bell(float x){return exp(-x*x);}
float hash(vec2 p) {
  vec3 x = fract(vec3(p.xyx)*vec3(.1031,.1030,.0973));
  x += dot(x,x.yzx+33.33);
  return fract((x.x+x.y)*x.z);
}
void main(){
  vec3 n = normalize(vN);
  vec3 v = normalize(cameraPosition-p);
  vec3 r = reflect(-v,n);
  vec3 key = normalize(vec3(-.71,.84,.31));
  vec3 side = normalize(vec3(.78,.17,-.49));
  vec3 sky = normalize(vec3(.18,.91,-.54));
  vec3 rim = normalize(vec3(-.88,.26,-.86));
  float fres=pow(1.-clamp(dot(v,n),0.,1.),4.);
  float h=slice.x;
  float edge=abs(slice.y);
  float cap=dot(n,axis);
  float ring=abs(cap);
  float barrel=1.-smoothstep(.2,.99,ring);
  float variation=hash(vec2(slice.w,16.));
  float theta=atan(local.z,local.x);
  float warp=theta+.15*h;
  float grain=hash(gl_FragCoord.xy)-.5;
  vec3 paper=vec3(.967,.959,.934);
  float hot=max(dot(n,key),0.);
  float diffuse=.18+.78*hot+.09*max(dot(n,side),0.);
  // Tight rim and long softboxes, in the same studio coordinate frame as
  // the matte resin. The pair of masked flats leave the bore in shadow.
  float source=pow(max(0.,dot(r,sky)),18.);
  float broad=pow(max(0.,dot(r,key)),4.);
  float reverse=pow(max(0.,dot(r,rim)),14.);
  float longStrip=bell((r.x+.82)*9.)*smoothstep(-.67,.35,r.y);
  float band=bell((r.x-.68)*12.)*smoothstep(-.78,.0,r.z);
  float window=pow(max(0.,dot(r,side)),9.);
  float shine=(.3*broad+.73*source+.41*reverse+.54*window+.11*longStrip+.11*band);
  float outside=smoothstep(.785,.99,radial);
  float inner=1.-smoothstep(.006,.28,radial);
  float foil=bell((edge-.803)*11.)*barrel;
  float border=bell((radial-.978)*302.);
  float btm=1.-smoothstep(-.9,-.18,slice.y);
  float machining=.5+.5*sin(799.*radial+1.42*variation);
  float micro=machining*(1.-smoothstep(.52,2.8,fwidth(radial)*799.));
  // Estimate how much of the sky is hidden by the next slice.
  float neighbour = sign(cap)*h;
  float overhang = clamp(.02+.046*neighbour/(1.018-abs(h)),.015,1.);
  float occlusion = 1.-.89*ring*(1.-smoothstep(1.-overhang-.09,1.-overhang,radial));
  occlusion=mix(occlusion,1.,smoothstep(.94,.969,neighbour));
  occlusion=mix(occlusion,.96,inspect*.35+focus*.4);
  if (abs(h)<.035) occlusion=mix(occlusion,.95,openAmount);
  vec3 vermilion = mix(vec3(.244,.042,.016),vec3(1.,.284,.072),min(1.,diffuse*1.26));
  vermilion+=vec3(.136,.034,.013)*(barrel*.78+smoothstep(-.58,.92,h)*.44);
  vermilion+=vec3(.037,.024,.017)*variation;
  vermilion*=mix(.65,1.,smoothstep(-.34,.87,p.y))+ .05*(1.-btm);
  vermilion+=vec3(.065,.019,.008)*sin(3.*theta+h);
  vermilion*=occlusion;
  vermilion+=paper*(.12*shine+.073*fres+.082*foil+.49*source);
  vermilion+=vec3(.126,.061,.02)*(.4+barrel)*bell((slice.y-.58)*3.);
  vermilion*=1.-.40*btm;
  vec3 black=vec3(.022,.022,.020)+vec3(.154,.156,.153)*diffuse;
  black+=vec3(.043,.041,.036)*outside*(.48+.52*sin(warp*3.));
  black*=occlusion*(.62+variation*.16+.19*barrel);
  black+=paper*(.53*shine+.093*fres+foil*.158+.19*border);
  black+=vec3(.056,.055,.052)*bell((slice.y-.58)*4.0);
  black*=1.-btm*.31;
  vec3 colour=vermilion;
  colour=mix(colour,black,smoothstep(.04,.63,inspect)*(1.-focus)*.93);
  colour=mix(colour,vermilion*1.045,focus);
  float enabled=smoothstep(slice.w,slice.w+1.,dose);
  colour=mix(colour,mix(black,vermilion*1.07,enabled),question);
  // Metal rim on the selected plate and precise degree marks on its face.
  float etched=smoothstep(.941,.952,radial)*(1.-smoothstep(.964,.971,radial));
  float cuts=pow(.5+.5*cos(theta*180.),3.)*etched;
  colour=mix(colour,paper,.62*cuts*(1.-smoothstep(.7,3.6,fwidth(theta)*180.)));
  colour+=.044*micro*ring+.032*grain;
  colour+=.07*foil*(1.-btm)+.045*border;
  colour*=1.-.47*inner;
  vec3 axial = mix(black*.88,vermilion, .12+.82*slice.z);
  axial+=vec3(.045,.045,.041)*ring*(.63+.32*micro);
  axial+=vec3(.31,.255,.193)*bell((radial-.036)*201.);
  axial+=vec3(.57,.168,.025)*bell((radial-.016)*44.);
  float engraving=pow(.5+.5*cos(theta*120.+slice.x*13.),8.)*(1.-smoothstep(.4,1.9,fwidth(theta)*120.));
  axial+=vec3(.42,.39,.32)*engraving*bell((radial-.174)*28.);
  axial+=.014*grain;
  colour=mix(colour,axial,smoothstep(.16,1.,transport));
  gl_FragColor=vec4(colour,1.);
}
