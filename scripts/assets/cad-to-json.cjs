// Tessellate a STEP or IGES file with occt-import-js and dump meshes as JSON.
// Usage: node scripts/assets/cad-to-json.cjs <input.step|.iges> <output.json> [deflection_m]
const fs = require("node:fs");
const path = require("node:path");
const occtFactory = require("occt-import-js");

async function main() {
  const [input, output, deflectionArg] = process.argv.slice(2);
  if (!input || !output) {
    throw new Error("Usage: cad-to-json.cjs <input.step|.iges> <output.json> [deflection_m]");
  }
  const occt = await occtFactory();
  const bytes = new Uint8Array(fs.readFileSync(input));
  const options = {
    linearUnit: "meter",
    linearDeflectionType: "absolute_value",
    linearDeflection: Number(deflectionArg || 0.0003),
    angularDeflection: 0.3,
  };
  const ext = path.extname(input).toLowerCase();
  const result = ext === ".iges" || ext === ".igs"
    ? occt.ReadIgesFile(bytes, options)
    : occt.ReadStepFile(bytes, options);
  if (!result.success) throw new Error("CAD conversion failed for " + input);
  const meshes = result.meshes.map((mesh, index) => ({
    index,
    name: mesh.name,
    color: mesh.color || null,
    position: Array.from(mesh.attributes.position.array),
    normal: mesh.attributes.normal ? Array.from(mesh.attributes.normal.array) : null,
    index_array: Array.from(mesh.index.array),
    brep_faces: mesh.brep_faces || null,
  }));
  fs.writeFileSync(output, JSON.stringify({ source: path.basename(input), meshes }));
  console.log(JSON.stringify({ meshes: meshes.length, triangles: meshes.reduce((a, m) => a + m.index_array.length / 3, 0) }));
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
