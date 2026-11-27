# Kitsune Tee

A short-sleeve T-shirt and jeans for the 7 Days to Die player, with a cat meme print: fitted on the female
body, relaxed on the male.
Nothing bought, nothing copied from the game: the mesh is made by script, the print by Qwen-Image.

The step by step tutorial built on this repo: https://tutorials.kitsuneden.net/player-outfits

To just wear it: copy `KitsuneTee/` into your `Mods` folder. It has a DLL (for the wardrobe), so EAC has to be off,
and a server needs the mod too. License: CC BY-NC-SA 4.0, see [NOTICE.md](NOTICE.md) (outfits you make with the
tools are yours).

## Pipeline

1. `py -3.12 tools/export_rig.py <player bundle dir> <ref>/rig.json` (the player rig, `baseRigPrefab`),
   `py -3.12 tools/export_body_ref.py <player bundle dir> <rig.json | -> <ref> [female|male]` and
   `py -3.12 tools/export_body_weights.py <player bundle dir> <ref> [female|male]`: the game's body, bind
   matrices, rig and bone weights, for fitting only. Run both for each sex (`-` skips the rig the second time).
   Keep `<ref>` out of the repo and out of the mod.
   The bundle dir is `<game>/Data/Addressables/Standalone/player_assets_entities/player`.
2. `py -3.12 tools/gen_print.py [lives horde loot screamer]`: prints into `art/prints/` (Qwen Studio running).
3. The pieces, into `build/`:
   - `py -3.12 tools/make_tee.py <ref> art/prints/horde.png female` (fitted) and
     `py -3.12 tools/make_tee.py <ref> - male loose`: the shirt mesh, weights and UVs, the print texture when a
     print is given, and `build/preview.png` / `build/preview_tee_male.png`.
   - `py -3.12 tools/make_jeans.py <ref> female` and `py -3.12 tools/make_jeans.py <ref> male loose`: the jeans
     (`build/jeans_<sex>.txt`, and from the female run the denim albedo and normal map). The jeans' UVs are a box
     projection into four quarters (front, back, each side), and the pockets, seams and stitching are painted in
     metres in each quarter, so one texture fits both sexes.
4. Unity 2022.3.62f3: `Unity.exe -batchmode -quit -projectPath UnityProject -executeMethod BuildKitsuneTee.Build
   -logFile build/unity-build.log -teeRef <ref> -teeOut KitsuneTee/Resources`.
   It builds four prefabs (female and male, tee and tee-and-jeans) into one bundle.
   The project is Linear on purpose (the game renders in Linear). The Unity project isn't in the repo: make one with
   `Unity.exe -batchmode -quit -createProject UnityProject`, then copy `unity/BuildKitsuneTee.cs` into
   `UnityProject/Assets/Editor/` and `unity/KitsunePlayerGear.shader` into `UnityProject/Assets/`.
5. Copy `KitsuneTee/` into a test client's `Mods`, `giveself kitsuneTee 1 1 true` (or `kitsuneTeeJeans`), click it
   up from the backpack and onto the doll.

Two items, two prefabs per sex in one bundle. The game has no legs slot: shirt and trousers are ONE Chest outfit, as
in vanilla. So `kitsuneTee` (prefab `gear{sex}KitsuneTee`) is the tee alone, and `kitsuneTeeJeans`
(`gear{sex}KitsuneTeeJeans`) is the tee and jeans as two sub-meshes, each with its own material, of one `body` mesh.

## Armor

Both items are light armor with the same stats as vanilla `armorPrimitiveOutfit` (it's cloth): 8 to 12.3 physical
and elemental resist over quality 1 to 6, 250 to 500 durability, one mod slot (two at quality 6). In game a
quality 3 tee and jeans showed 9.8 armor and 350 durability. The stats live in an `effect_group` on each item:
`Extends` copies properties only, never effect groups, so `kitsuneTeeJeans` repeats it. Without an
`effect_group` a chest item is a look only, like the DLC `armorCasualOutfit`.
Copies given before 0.0.7 have quality 0 (0.1 armor, 0 durability): give fresh ones with
`giveself kitsuneTeeJeans <quality 1-6> 1 true`.

## Cosmetic (wardrobe look)

Wear any chest armor for the stats and show the tee, or the tee and jeans, on top. This takes a small DLL,
`KitsuneTee.dll`, built from `src/` with `dotnet build -c Release` (it writes into `KitsuneTee/`).

Why a DLL: the wardrobe already lists both items (any armor is a cosmetic unless its XML says
`IsCosmetic="false"`), but a look can only be applied once it is unlocked, and unlocking only works for items in
the game's cosmetic mapping, a name to id table it rebuilds from code on every items load
(`Equipment.SetupCosmeticMapping`). There's no XML for it. The DLL adds two rows after the table is built:
`kitsuneTee` = 7461001 and `kitsuneTeeJeans` = 7461002. The ids are written into player saves, so they never change.

In game:
1. Scrap a copy once (backpack, or at a workstation). That unlocks the look for this player.
2. Open the Cosmetics window (the hanger on the character panel), Chest tab, pick Kitsune Tee and Jeans, Apply
   Cosmetic.
3. Wear whatever chest armor you like. The doll and the world show the tee; the armor, durability and mods are
   the worn item's.

Seen in game at 0.0.8 on Allie: a quality 1 Primitive Outfit worn (7.9 light armor, 250 durability), the tee and
jeans shown. `build/ingame_cosmetic_wardrobe.jpg`, `_3p.jpg`, `_stats.jpg`.

Each look unlocks on its own: with only the tee and jeans scrapped, the tee alone stays grey in the list and Apply
Cosmetic does nothing for it (`build/ingame_cosmetic_tee_locked.jpg`).

On a server, the server needs the mod too (DLL included): the character, its unlocks and its worn look live in the
server's save. Seen on a local dedicated server (V3.4.0 b6, client b10): a fresh character saw both looks locked,
scrapped one tee and jeans, applied the look, and still wore it after leaving and rejoining
(`build/ingame_cosmetic_server_3p.jpg`). A full server restart wasn't tried.

Removing the mod is safe: the save loaded with the log line `Unknown cosmetic id 7461002 in slot 1; slot cleared`
and the plain worn armor showed (`build/ingame_cosmetic_mod_removed.jpg`). The unlock is kept, though: the game
keeps unknown ids in the unlocked list, so with the mod back the look applied again without another scrap
(`build/ingame_cosmetic_mod_back.jpg`). What happens to tee items in the backpack while the mod is gone wasn't
checked.

## Fitted and loose

Both fits start the same way: a signed distance to the body on a 5 mm grid, a closing (dilate, then erode) so the
cloth bridges dips, and marching cubes.

- Fitted (female): the jeans sit 3 mm off the skin and the tee 6 mm, so the tee's hem lies over the waistband.
- Loose (male), the tee: 12 mm gap, a 4 cm closing, and a "hang": below the chest each horizontal slice of the
  field can only come in 15 cm per metre dropped, so the shirt falls from the chest instead of following the waist.
  Plus 2.2 cm ease and a 1.2 cm blur, so the pecs and abs don't show through. The hang uses the torso alone,
  with the sign taken from the whole body; a signed distance to the armless torso leaks "inside" out through
  the armholes and hangs a curtain off the arm.
- Loose (male), the jeans: still fitted at the waistband, then each leg hangs from just below the crotch (6 cm per
  metre taper), with ease growing to 1.6 cm by the knee, kept 8 mm apart so the legs don't merge, and a light
  blur. Straight legs instead of traced knees and calves.
- Both loose pieces keep a floor of `D - GAP`, so the blur never pulls the cloth into the body. The male jeans sit
  at least 16 mm inside the tee in the overlap band.

Seen in game at 0.0.6 on a male profile (Hank): `build/ingame_male_front.jpg`, `_back.jpg`, `_3p.jpg`.
