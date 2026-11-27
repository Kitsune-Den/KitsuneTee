using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEngine;

// Kitsune tee (and jeans): turns tools/make_tee.py's and tools/make_jeans.py's meshes into 7D2D player gear
// (SDCS prefabs in one asset bundle).
//   Unity.exe -batchmode -quit -projectPath UnityProject -executeMethod BuildKitsuneTee.Build -logFile <log>
//       -teeRef <dir with {female,male}_body_bind.csv and player_rig.csv> -teeOut <the mod's Resources dir>
// Reads ../build/{tee,jeans}_{female,male}.txt and ../build/T_Kitsune{Tee,Jeans}_*.png next to this project.
//
// What the game needs from a gear prefab (SDCS):
//  * a child named like the item's TransformName ("body") with a SkinnedMeshRenderer,
//  * the player rig under the root (Origin, Hips, ...), bones found by name when the game stitches it on,
//  * bind poses that match the player body's, so the clothes follow the same skeleton,
//  * a shader with a _ClipFPV property, and vertex colour red on what to hide in first person.
// The game has no legs slot: an outfit is ONE Chest item whose "body" part holds shirt and trousers. So the
// tee-and-jeans look is its own prefab, with both pieces as sub-meshes of one "body" mesh.
public static class BuildKitsuneTee
{
    private const string Dir = "Assets/KitsuneTee";
    private const string BundleName = "kitsunetee.unity3d";
    private const string ModBundle = "KitsuneTee.unity3d";

    private class Piece
    {
        public string[] AllBones;
        public List<Vector3> V = new List<Vector3>(), N = new List<Vector3>();
        public List<Vector2> UV = new List<Vector2>();
        public List<Color> Col = new List<Color>();
        public List<(int b, float w)[]> W = new List<(int b, float w)[]>();
        public List<int> Tris = new List<int>();
        public Material Mat;
    }

    public static void Build()
    {
        string refDir = Arg("-teeRef"), outDir = Arg("-teeOut");
        if (refDir == null || outDir == null) { Debug.LogError("[tee] needs -teeRef and -teeOut"); return; }
        string build = Path.GetFullPath(Path.Combine(Application.dataPath, "..", "..", "build"));

        // The game renders in the Linear colour space. Shaders built in a Gamma project compile for Gamma and
        // come out washed out in game, even though the textures are the same.
        if (PlayerSettings.colorSpace != ColorSpace.Linear) { PlayerSettings.colorSpace = ColorSpace.Linear; AssetDatabase.SaveAssets(); }
        Directory.CreateDirectory(Dir);
        var shader = Shader.Find("Kitsune/PlayerGear");
        if (shader == null) { Debug.LogError("[tee] shader Kitsune/PlayerGear missing"); return; }

        // ---- The player's rig (bone names, rest pose; the game rebinds by name) and, per sex, the bind matrices.
        var rig = File.ReadLines(Path.Combine(refDir, "player_rig.csv")).Select(l => l.Split(',')).ToList();
        var teeMat = MakeMaterial(shader, build, "KitsuneTee", 0.12f);      // cotton
        var jeansMat = MakeMaterial(shader, build, "KitsuneJeans", 0.18f);  // denim

        // The female pieces are fitted, the male ones loose (make_tee.py / make_jeans.py "loose"); same textures.
        var prefabs = new List<string>();
        foreach (var (sex, Sex) in new[] { ("female", "Female"), ("male", "Male") })
        {
            var bind = new Dictionary<string, Matrix4x4>();
            foreach (var line in File.ReadLines(Path.Combine(refDir, $"{sex}_body_bind.csv")))
            {
                var p = line.Split(',');
                var m = new Matrix4x4();
                for (int i = 0; i < 16; i++) m[i / 4, i % 4] = F(p[1 + i]);
                bind[p[0]] = m;
            }
            var tee = LoadPiece(build, $"tee_{sex}.txt");
            tee.Mat = teeMat;
            var jeans = LoadPiece(build, $"jeans_{sex}.txt");
            jeans.Mat = jeansMat;
            prefabs.Add(MakePrefab($"gear{Sex}KitsuneTee", new[] { tee }, bind, rig));
            prefabs.Add(MakePrefab($"gear{Sex}KitsuneTeeJeans", new[] { tee, jeans }, bind, rig));
        }
        AssetDatabase.SaveAssets();

        // ---- The bundle.
        var tmp = Path.GetFullPath("Temp/teebundles");
        Directory.CreateDirectory(tmp);
        BuildPipeline.BuildAssetBundles(tmp, new[] { new AssetBundleBuild { assetBundleName = BundleName, assetNames = prefabs.ToArray() } },
            BuildAssetBundleOptions.ChunkBasedCompression, BuildTarget.StandaloneWindows64);
        Directory.CreateDirectory(outDir);
        File.Copy(Path.Combine(tmp, BundleName), Path.Combine(outDir, ModBundle), true);
        Debug.Log($"[tee] bundle {new FileInfo(Path.Combine(outDir, ModBundle)).Length / 1024} KB -> {outDir} (colour space {PlayerSettings.colorSpace})");
    }

    private static Piece LoadPiece(string build, string file)
    {
        var pc = new Piece();
        foreach (var line in File.ReadLines(Path.Combine(build, file)))
        {
            var p = line.Split(' ');
            if (p[0] == "bones") pc.AllBones = p.Skip(1).ToArray();
            else if (p[0] == "v")
            {
                pc.V.Add(new Vector3(F(p[1]), F(p[2]), F(p[3])));
                pc.N.Add(new Vector3(F(p[4]), F(p[5]), F(p[6])));
                pc.UV.Add(new Vector2(F(p[7]), F(p[8])));
                pc.Col.Add(p[9] == "1" ? Color.red : Color.black);
                pc.W.Add(Enumerable.Range(0, 4).Select(k => (int.Parse(p[10 + 2 * k]), F(p[11 + 2 * k]))).ToArray());
            }
            else if (p[0] == "f") pc.Tris.AddRange(p.Skip(1).Select(int.Parse));
        }
        return pc;
    }

    private static Material MakeMaterial(Shader shader, string build, string name, float gloss)
    {
        string texPath = $"{Dir}/T_{name}_BaseColor.png";
        File.Copy(Path.Combine(build, $"T_{name}_BaseColor.png"), texPath, true);
        AssetDatabase.ImportAsset(texPath);
        var ti = (TextureImporter)AssetImporter.GetAtPath(texPath);
        ti.sRGBTexture = true;
        ti.maxTextureSize = 2048;
        ti.textureCompression = TextureImporterCompression.CompressedHQ;
        ti.SaveAndReimport();
        var mat = new Material(shader) { name = name };
        mat.SetTexture("_MainTex", AssetDatabase.LoadAssetAtPath<Texture2D>(texPath));
        // Optional normal map (the jeans' seams, stitches, pockets and twill), tangent space, +v up.
        string nrmSrc = Path.Combine(build, $"T_{name}_Normal.png");
        if (File.Exists(nrmSrc))
        {
            string nrmPath = $"{Dir}/T_{name}_Normal.png";
            File.Copy(nrmSrc, nrmPath, true);
            AssetDatabase.ImportAsset(nrmPath);
            var ni = (TextureImporter)AssetImporter.GetAtPath(nrmPath);
            ni.textureType = TextureImporterType.NormalMap;
            ni.maxTextureSize = 2048;
            ni.textureCompression = TextureImporterCompression.CompressedHQ;
            ni.SaveAndReimport();
            mat.SetTexture("_BumpMap", AssetDatabase.LoadAssetAtPath<Texture2D>(nrmPath));
            mat.SetFloat("_BumpScale", 1f);
        }
        mat.SetFloat("_Metallic", 0f);
        mat.SetFloat("_Glossiness", gloss);
        AssetDatabase.CreateAsset(mat, $"{Dir}/{name}.mat");
        return mat;
    }

    // One "body" part: every piece becomes a sub-mesh (with its own material) of one skinned mesh.
    private static string MakePrefab(string prefabName, Piece[] pieces, Dictionary<string, Matrix4x4> bind, List<string[]> rig)
    {
        var allBones = pieces[0].AllBones;
        var used = pieces.SelectMany(pc => pc.W.SelectMany(x => x)).Where(x => x.w > 0f).Select(x => x.b).Distinct().OrderBy(b => b).ToList();
        var index = used.Select((b, i) => (b, i)).ToDictionary(x => x.b, x => x.i);
        var names = used.Select(b => allBones[b]).ToList();

        var v = new List<Vector3>(); var n = new List<Vector3>(); var uv = new List<Vector2>(); var col = new List<Color>();
        var bw = new List<BoneWeight>();
        var subs = new List<List<int>>();
        foreach (var pc in pieces)
        {
            // Both sides: the inside shows through the openings. The back faces get their own copies of the
            // vertices with the normals turned round.
            int start = v.Count, c = pc.V.Count;
            v.AddRange(pc.V); v.AddRange(pc.V);
            n.AddRange(pc.N); n.AddRange(pc.N.Select(x => -x));
            uv.AddRange(pc.UV); uv.AddRange(pc.UV);
            col.AddRange(pc.Col); col.AddRange(pc.Col);
            var w = pc.W.Select(x =>
            {
                var r = new BoneWeight();
                var s = x.Where(y => y.w > 0f).ToArray();
                if (s.Length > 0) { r.boneIndex0 = index[s[0].b]; r.weight0 = s[0].w; }
                if (s.Length > 1) { r.boneIndex1 = index[s[1].b]; r.weight1 = s[1].w; }
                if (s.Length > 2) { r.boneIndex2 = index[s[2].b]; r.weight2 = s[2].w; }
                if (s.Length > 3) { r.boneIndex3 = index[s[3].b]; r.weight3 = s[3].w; }
                return r;
            }).ToList();
            bw.AddRange(w); bw.AddRange(w);
            var t = pc.Tris.Select(i => i + start).ToList();
            for (int k = 0; k < pc.Tris.Count; k += 3)
            { t.Add(pc.Tris[k] + start + c); t.Add(pc.Tris[k + 2] + start + c); t.Add(pc.Tris[k + 1] + start + c); }
            subs.Add(t);
        }
        var mesh = new Mesh { name = prefabName + "_body", indexFormat = UnityEngine.Rendering.IndexFormat.UInt32 };
        mesh.SetVertices(v);
        mesh.SetNormals(n);
        mesh.SetUVs(0, uv);
        mesh.SetColors(col);
        mesh.boneWeights = bw.ToArray();
        mesh.subMeshCount = subs.Count;
        for (int s = 0; s < subs.Count; s++) mesh.SetTriangles(subs[s], s);
        mesh.bindposes = names.Select(b => bind[b]).ToArray();
        mesh.RecalculateBounds();
        mesh.RecalculateTangents();
        AssetDatabase.CreateAsset(mesh, $"{Dir}/{prefabName}_body.asset");

        // ---- The prefab: the part, then the player rig (rest pose; the game rebinds by name).
        var root = new GameObject(prefabName);
        var part = new GameObject("body");
        part.transform.SetParent(root.transform, false);
        var made = new Dictionary<string, Transform>();
        foreach (var r in rig.Skip(1))   // row 0 is the rig prefab's own root
        {
            if (made.ContainsKey(r[0])) continue;
            var t = new GameObject(r[0]).transform;
            t.SetParent(made.TryGetValue(r[1], out var up) ? up : root.transform, false);
            t.localPosition = new Vector3(F(r[2]), F(r[3]), F(r[4]));
            t.localRotation = new Quaternion(F(r[5]), F(r[6]), F(r[7]), F(r[8]));
            t.localScale = new Vector3(F(r[9]), F(r[10]), F(r[11]));
            made[r[0]] = t;
        }
        var smr = part.AddComponent<SkinnedMeshRenderer>();
        smr.sharedMesh = mesh;
        smr.bones = names.Select(b => made[b]).ToArray();
        smr.rootBone = made["Hips"];
        smr.sharedMaterials = pieces.Select(pc => pc.Mat).ToArray();
        smr.updateWhenOffscreen = true;
        string prefabPath = $"{Dir}/{prefabName}.prefab";
        PrefabUtility.SaveAsPrefabAsset(root, prefabPath);
        Object.DestroyImmediate(root);
        Debug.Log($"[tee] {prefabName}: {v.Count} verts ({col.Count(x => x.r > 0f)} hidden in first person), {subs.Sum(s => s.Count) / 3} tris, {subs.Count} sub-meshes, bones {string.Join(" ", names)}");
        return prefabPath;
    }

    private static float F(string s) => float.Parse(s, CultureInfo.InvariantCulture);

    private static string Arg(string name)
    {
        var a = System.Environment.GetCommandLineArgs();
        int i = System.Array.IndexOf(a, name);
        return i >= 0 && i + 1 < a.Length ? a[i + 1] : null;
    }
}
