/** Submit the two D2 bottles to texture V3.5 using the installed Tripo client.
 * No credential is copied or printed. CLI texture whitelist predates V3.5;
 * use its existing authenticated task engine with the explicit V3 API payload.
 */
import { execFileSync } from 'node:child_process';
import { readFile, writeFile, mkdir, realpath } from 'node:fs/promises';
import { dirname, resolve, join } from 'node:path';
import { pathToFileURL } from 'node:url';

const dist = dirname(await realpath(execFileSync('which', ['tripo'], {encoding:'utf8'}).trim()));
const moduleAt = (path) => import(pathToFileURL(join(dist,path)).href);
const { installProxyFromEnv } = await moduleAt('core/proxy.js');
await installProxyFromEnv();
const { TripoClient } = await moduleAt('core/client.js');
const { uploadLocalFile } = await moduleAt('core/upload.js');
const { runTask } = await moduleAt('core/task-service.js');
const root = resolve('.');
const output = resolve(process.argv[2] || 'tasks/d2/sources/texture-v35');
await mkdir(output, {recursive:true});
const catalog = JSON.parse(await readFile('tasks/d2/products-p2-v1/manifest.json','utf8'));
const client = new TripoClient();
const results = await Promise.allSettled(['milk','water'].map(async name => {
 const folder=join(output,name); await mkdir(folder,{recursive:false});
 const token=await uploadLocalFile(client,join(root,'tasks/d2/products-p2-v1',name,'reference.png'));
 const payload={input:catalog.assets[name].source.task_id,model:'v3.5-20260815',texture_quality:'extreme',pbr:true,delight:true,texture_seed:42,texture_alignment:'original_image',texture_prompt:{image:{file_token:token}}};
 await writeFile(join(folder,'request.json'),JSON.stringify(payload,null,2)+'\n');
 const result=await runTask({client,request:{endpoint:'/v3/models/texture',payload},taskType:'texture_model',name:`d2-${name}-texture-v35`,outDir:folder,timeoutMs:1800000});
 await writeFile(join(folder,'result.json'),JSON.stringify(result,null,2)+'\n');
 console.log(name,result.status,result.task_id);
 return result;
}));
await writeFile(join(output,'results.json'),JSON.stringify(results,null,2)+'\n');
for (const result of results) if(result.status==='rejected') { console.error(String(result.reason)); process.exitCode=1; }
