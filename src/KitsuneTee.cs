using HarmonyLib;

// Kitsune Tee as a wardrobe look: wear any armor for the stats and show the tee (or the tee and jeans) on top.
//
// The wardrobe already lists every ItemClassArmor with IsCosmetic (true unless the XML says otherwise), but a
// look can only be applied once it is unlocked, and unlocking (scrapping the item, in the backpack or at a
// workstation) only works for items in the cosmetic mapping, a name <-> id table the game rebuilds from scratch on
// every items load (Equipment.SetupCosmeticMapping). So this adds our two items to that table after it is built.
//
// The ids are written into player saves (worn looks and unlocked looks). Never change or reuse them. An id the game
// doesn't know (the mod removed) only logs a warning and clears that slot.
public class KitsuneTeeMod : IModApi
{
    public void InitMod(Mod _modInstance)
    {
        new Harmony("com.kitsuneden.kitsunetee").PatchAll(typeof(KitsuneTeeMod).Assembly);
        Log.Out("[KitsuneTee] cosmetic mapping patch ready");
    }
}

[HarmonyPatch(typeof(Equipment), nameof(Equipment.SetupCosmeticMapping))]
public static class KitsuneTeeCosmeticMapping
{
    // Far from the vanilla ids (1 to 158, 1015 to 1017) and, we hope, from other mods'.
    private static readonly (int id, string name)[] Looks =
    {
        (7461001, "kitsuneTee"),
        (7461002, "kitsuneTeeJeans"),
    };

    public static void Postfix()
    {
        foreach (var (id, name) in Looks)
        {
            if (Equipment.CosmeticMappingStringID.TryGetValue(name, out int had))
            {
                if (had != id) Log.Warning($"[KitsuneTee] '{name}' is already a cosmetic with id {had}; leaving it");
                continue;
            }
            if (Equipment.CosmeticMappingIDString.TryGetValue(id, out string taken))
            {
                KLog.Error($"[KitsuneTee] cosmetic id {id} is already used by '{taken}'; '{name}' is not a wardrobe look");
                continue;
            }
            Equipment.AddCosmeticMapping(id, name);
        }
        Log.Out("[KitsuneTee] wardrobe looks mapped: kitsuneTee, kitsuneTeeJeans");
    }
}
