// the look of the boats, as boats.js drew it for the pictures, made ready for this page (corners as whole numbers)
import { FRAG as F } from './data/boat.glsl.js';
const end = '+ ex, vP), d); }'; if (!F.includes(end)) throw new Error('boat shader');
export const FRAG = F.replace(end, '+ ex, vP), uFlip > .5 ? 1000. / max(d, 1.) : 1.); }').replaceAll('varying ', 'in ');
export const VERT = `layout(location = 0) in vec3 aP; layout(location = 1) in vec4 aN; layout(location = 2) in vec3 aC; layout(location = 3) in vec4 aQ; out vec3 vN, vC, vL; out vec4 vQ; out float vK; uniform mat4 uM;
void main() { vL = aP / 300.; vec3 a = mat3(uM) * (aN.xyz / 127.); float k = aN.w; vN = vec3(a.x, -a.z, a.y); vC = aC; vQ = aQ; vK = k; gl_Position = place((uM * vec4(vL, 1.)).xyz); if (k > 1.5 && k < 2.5 || k > 9.5 && k < 11.5) gl_Position.z += projectionMatrix[3][2] * .08 / gl_Position.w; }`;
