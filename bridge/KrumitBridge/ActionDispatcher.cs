using System;
using System.Collections;
using System.Collections.Generic;
using System.Reflection;
using Code.dungeon;
using Code.dungeon.ui;
using DG.Tweening;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using UnityEngine;
using UnityEngine.UI;

namespace KrumitBridge
{
    public static class ActionDispatcher
    {
        private static readonly BindingFlags PrivateFlags =
            BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public;

        private static string Ok(object payload = null)
        {
            if (payload == null)
            {
                return JsonConvert.SerializeObject(new { ok = true });
            }
            return JsonConvert.SerializeObject(payload);
        }

        private static string Err(string message)
        {
            return JsonConvert.SerializeObject(new { ok = false, error = message });
        }

        private static void InvokePrivate(object target, string methodName, params object[] args)
        {
            if (target == null) throw new InvalidOperationException($"Target is null when invoking {methodName}");
            var method = target.GetType().GetMethod(methodName, PrivateFlags);
            if (method == null) throw new MissingMethodException(target.GetType().Name, methodName);
            method.Invoke(target, args);
        }

        private static void SetPrivateField(object target, string fieldName, object value)
        {
            if (target == null) throw new InvalidOperationException($"Target is null when setting {fieldName}");
            var field = target.GetType().GetField(fieldName, PrivateFlags);
            if (field == null) throw new MissingFieldException(target.GetType().Name, fieldName);
            field.SetValue(target, value);
        }

        public static string SetSpeed(string body, ref float targetTimeScale)
        {
            var save = Singleton<Storage>.Instance?.ActiveSave;
            if (save == null)
            {
                return Err("ActiveSave not loaded yet (wait for GameScene)");
            }

            var req = string.IsNullOrWhiteSpace(body) ? new JObject() : JObject.Parse(body);

            if (req.TryGetValue("timeScale", out var tsTok) && tsTok.Type != JTokenType.Null)
            {
                float ts = tsTok.Value<float>();
                if (ts <= 0f) return Err("timeScale must be > 0");
                targetTimeScale = Mathf.Clamp(ts, 0.05f, 100f);
                Time.timeScale = targetTimeScale;
            }

            bool saveChanged = false;

            if (req.TryGetValue("animationSpeed", out var animTok) && animTok.Type != JTokenType.Null)
            {
                float animSpeed = animTok.Value<float>();
                if (animSpeed <= 0f) return Err("animationSpeed must be > 0");
                save.AnimationSpeed = animSpeed;
                saveChanged = true;
                if (CurrentRun.Meta != null && CurrentRun.Dungeon != null)
                {
                    try { Effect.NotifyFastAnimationToggled(animSpeed >= 10f); } catch { }
                }
            }

            if (req.TryGetValue("skipTutorials", out var skipTok) && skipTok.Type == JTokenType.Boolean && skipTok.Value<bool>())
            {
                SkipAllTutorials();
                saveChanged = false; // SkipAllTutorials already calls SaveImmediately
            }
            else if (saveChanged)
            {
                save.SaveImmediately();
            }

            return Ok(new
            {
                ok = true,
                timeScale = targetTimeScale,
                animationSpeed = save.AnimationSpeed
            });
        }

        public static void SkipAllTutorials()
        {
            var storage = Singleton<Storage>.Instance;
            var save = storage != null ? storage.ActiveSave : null;
            if (save == null) return;

            save.HasCompletedMainTutorial = true;
            save.HasSeenPoisonedTutorial = true;
            save.HasSeenBurnTutorial = true;
            save.HasSeenAmoredEnemyTutorial = true;
            save.HasSeenStunnedEnemyTutorial = true;
            save.HasSeenParryTutorial = true;
            save.HasSeenFrozenTutorial = true;
            save.HasSeenPiercingTutorial = true;
            save.HasSeenQuickTutorial = true;
            save.HasSeenFirstMapTutorial = true;
            save.HasSeenFirstDeathTutorial = true;
            save.HasSeenPrestigeTutorial = true;
            save.HasSeenShopTutorial = true;
            save.HasSeenMischiefOverwhelmedTutorial = true;
            save.HasSeenCorruptedTutorial = true;
            save.HasSeenRegenerationTutorial = true;
            save.HasSeenMischiefFleeTutorial = true;
            save.HasSeenReplaceTutorial = true;
            save.hasSeenMobileAttackPatternTutorial = true;
            save.hasSeenMarkTutorial = true;
            save.hasSeenCompanionBasicTutorial = true;
            save.hasSeenCompanionLevelingTutorial = true;
            save.hasSeenBleedTutorial = true;
            save.hasSeenTrapsTutorial = true;
            save.hasSeenTagTeamTutorial = true;
            save.hasSeenPushTutorial = true;
            save.SaveImmediately();
        }

        private static void DismissActiveIntroSafely()
        {
            var intro = UnityEngine.Object.FindObjectOfType<IntroScene>();
            if (intro == null || !intro.gameObject.activeInHierarchy) return;

            try
            {
                var anim = StateSerializer.GetPrivateField<IEnumerator>(intro, "_introAnimation");
                if (anim != null && CoroutineHandler.Instance != null)
                {
                    CoroutineHandler.Instance.StopCoroutine(anim);
                }
            }
            catch { }

            try
            {
                var spineGo = StateSerializer.GetPrivateField<GameObject>(intro, "_introSpineAnimation");
                if (spineGo != null) spineGo.SetActive(false);
            }
            catch { }

            try
            {
                if (ViewLocator.Instance?.MainCamera != null)
                {
                    var camPos = ViewLocator.Instance.MainCamera.gameObject.transform.position;
                    ViewLocator.Instance.MainCamera.gameObject.transform.position = new Vector3(0f, 0f, camPos.z);
                }
            }
            catch { }

            intro.gameObject.SetActive(false);
        }

        private static void CleanupNonStackOverlays()
        {
            try
            {
                var menu = UnityEngine.Object.FindObjectOfType<MainMenuButtons>();
                if (menu != null && menu.gameObject.activeInHierarchy)
                {
                    try { menu.Dismiss(); } catch { }
                    if (menu.Shade != null) menu.Shade.SetActive(false);
                    menu.gameObject.SetActive(false);
                }
            }
            catch { }

            try
            {
                var ds = UnityEngine.Object.FindObjectOfType<DefeatScreen>();
                if (ds != null && ds.gameObject.activeInHierarchy)
                {
                    ds.OkCancelBottomBar?.Dismiss();
                    ds.Shade?.Dismiss();
                    ds.gameObject.SetActive(false);
                }
            }
            catch { }

            try
            {
                var map = UnityEngine.Object.FindObjectOfType<NavigableMap>();
                if (map != null && map.gameObject.activeInHierarchy)
                {
                    map.gameObject.SetActive(false);
                }
            }
            catch { }

            try
            {
                if (ViewLocator.Instance?.UpgradeBottomBarView != null)
                {
                    ViewLocator.Instance.UpgradeBottomBarView.Dismiss();
                }
            }
            catch { }

            try
            {
                var sd = UnityEngine.Object.FindObjectOfType<StandaloneDialog>();
                if (sd != null)
                {
                    sd.IsBlocking = false;
                    sd.gameObject.SetActive(false);
                }
            }
            catch { }

            try
            {
                if (TutorialMessageView.Instance != null)
                {
                    TutorialMessageView.Instance.Dismiss();
                }
            }
            catch { }

            try { PerkBar.Hide(); } catch { }
            try { TileToolTip.Instance?.Dismiss(); } catch { }
            try { SettingsBar.Hide(); } catch { }
        }

        private static void ForceClearUiStackManager()
        {
            try
            {
                var inst = UiStackManager.GetInstance();
                if (inst != null)
                {
                    var map = StateSerializer.GetPrivateField<Dictionary<string, List<StackableUi>>>(inst, "_channelToStackMap");
                    if (map != null)
                    {
                        foreach (var kv in map)
                        {
                            if (kv.Value == null) continue;
                            foreach (var ui in kv.Value)
                            {
                                try
                                {
                                    var go = ui?.GetGameObject();
                                    if (go != null) go.SetActive(false);
                                }
                                catch { }
                            }
                        }
                        map.Clear();
                    }
                    try { SetPrivateField(inst, "_focusedChannel", "main"); } catch { }
                }
            }
            catch { }
            try { UiStackManager.Initialize(); } catch { }
        }

        private static void DrainUiChannel(string channel)
        {
            for (int guard = 0; guard < 16 && UiStackManager.GetDepth(channel) > 0; guard++)
            {
                var topUi = UiStackManager.Peek(channel);
                try
                {
                    UiStackManager.Pop(channel);
                }
                catch
                {
                    try
                    {
                        var go = topUi?.GetGameObject();
                        if (go != null) go.SetActive(false);
                    }
                    catch { }
                    break;
                }
            }
        }

        internal static void ResetGameForNewRun()
        {
            DOTween.KillAll(false);
            try { CoroutineHandler.Instance?.StopAllCoroutines(); } catch { }
            try { ViewLocator.Instance?.StopAllCoroutines(); } catch { }

            // Drain UiStackManager stacks BEFORE deactivating/nulling BattleScene or overlays
            DrainUiChannel("tutorial");
            DrainUiChannel("main");
            if (UiStackManager.GetDepth("main") > 0 || UiStackManager.GetDepth("tutorial") > 0)
            {
                ForceClearUiStackManager();
            }

            DismissActiveIntroSafely();
            CleanupNonStackOverlays();
            SkipAllTutorials();

            try
            {
                Cleanup.Reset(true);
            }
            catch
            {
                ForceClearUiStackManager();
                CurrentRun.ClearDungeonState();
            }

            // Guarantee BattleScene, BeltView/BeltSlots, AcquireTileBar, and stack channels are completely cleared
            try
            {
                if (ViewLocator.Instance != null)
                {
                    if (ViewLocator.Instance.BattleScene != null)
                    {
                        var bs = ViewLocator.Instance.BattleScene;
                        try { bs.HeroCardView?.SetActive(false); } catch { }
                        try { bs.CancelButton?.SetActive(false); } catch { }
                        try { bs.FleeButton?.SetActive(false); } catch { }
                        try { bs.gameObject.SetActive(false); } catch { }
                        ViewLocator.Instance.BattleScene = null;
                    }
                    if (ViewLocator.Instance.BeltView != null)
                    {
                        var bv = ViewLocator.Instance.BeltView;
                        if (bv.BeltSlots != null)
                        {
                            foreach (var slotGo in bv.BeltSlots)
                            {
                                if (slotGo == null) continue;
                                while (slotGo.transform.childCount > 0)
                                {
                                    var child = slotGo.transform.GetChild(0).gameObject;
                                    child.SetActive(false);
                                    child.transform.SetParent(null);
                                }
                            }
                        }
                        try
                        {
                            bv.Show();
                            DOTween.Kill(bv.gameObject.transform, true);
                            bv.IsHidden = false;
                            if (StateSerializer.GetPrivateField<Transform>(bv, "_originalParent") != null)
                            {
                                bv.ResetParent();
                            }
                        }
                        catch { }
                    }
                    try { MonsterAttackPatternView.Dismiss(); } catch { }
                    if (ViewLocator.Instance.AcquireTileBar != null)
                    {
                        try { ViewLocator.Instance.AcquireTileBar.gameObject.SetActive(false); } catch { }
                        ViewLocator.Instance.AcquireTileBar = null;
                    }
                    if (ViewLocator.Instance.CurrentItemScreenCancelButton != null)
                    {
                        try { ViewLocator.Instance.CurrentItemScreenCancelButton.SetActive(false); } catch { }
                        ViewLocator.Instance.CurrentItemScreenCancelButton = null;
                    }
                }
            }
            catch { }

            if (UiStackManager.GetDepth("main") > 0 || UiStackManager.GetDepth("tutorial") > 0)
            {
                ForceClearUiStackManager();
            }

            DOTween.KillAll(false);
            try { CoroutineHandler.Instance?.StopAllCoroutines(); } catch { }
            try { ViewLocator.Instance?.StopAllCoroutines(); } catch { }
            CurrentRun.DeleteSave();
        }

        internal static void SetHeroLevel(HeroClass heroClass, int level)
        {
            var save = Singleton<Storage>.Instance?.ActiveSave;
            if (save == null) return;

            int clamped = Mathf.Clamp(level, 0, HeroUtil.MAX_HERO_LEVEL);
            int targetXp = HeroUtil.GetTotalXpRequiredForLevel(clamped);
            switch (heroClass)
            {
                case HeroClass.warrior:
                    save.BrunoXp = targetXp;
                    break;
                case HeroClass.mage:
                    save.GreybeardXp = targetXp;
                    break;
                case HeroClass.rogue:
                    save.MischiefXp = targetXp;
                    break;
                case HeroClass.necromancer:
                    save.MuldorfXp = targetXp;
                    break;
                case HeroClass.priest:
                    save.RoseXp = targetXp;
                    break;
                case HeroClass.hunter:
                    save.VarfaXp = targetXp;
                    break;
            }
            save.BuildDerivedFields();
            save.SaveImmediately();
        }

        public static string StartNewRun(string body)
        {
            if (Singleton<Storage>.Instance?.ActiveSave == null)
            {
                return Err("ActiveSave not loaded yet (wait for GameScene)");
            }

            var req = string.IsNullOrWhiteSpace(body) ? new JObject() : JObject.Parse(body);

            string heroStr = req.Value<string>("hero") ?? "warrior";
            if (!Enum.TryParse<HeroClass>(heroStr, true, out var heroClass)
                || heroClass == HeroClass.unknown
                || heroClass == HeroClass.neutral)
            {
                return Err($"Invalid hero class: '{heroStr}'");
            }

            int seed = (req.TryGetValue("seed", out var seedTok) && seedTok.Type != JTokenType.Null)
                ? seedTok.Value<int>()
                : new System.Random().Next();

            int prestige = (req.TryGetValue("prestige", out var prestigeTok) && prestigeTok.Type != JTokenType.Null)
                ? Mathf.Clamp(prestigeTok.Value<int>(), 0, Prestige.CurrentMaxLevel)
                : 0;

            int? heroLevel = (req.TryGetValue("heroLevel", out var lvlTok) && lvlTok.Type != JTokenType.Null)
                ? Mathf.Clamp(lvlTok.Value<int>(), 0, HeroUtil.MAX_HERO_LEVEL)
                : (int?)null;

            bool skipMap = !req.TryGetValue("skipMap", out var skipMapTok)
                || skipMapTok.Type == JTokenType.Null
                || skipMapTok.Value<bool>();

            ResetGameForNewRun();

            if (heroLevel.HasValue)
            {
                SetHeroLevel(heroClass, heroLevel.Value);
            }

            Timeline.Instance.QueueAction(new CreateNewRunTask());
            Timeline.Instance.QueueAction(new ActionTask(() =>
            {
                CurrentRun.Meta.Seed = seed;
                CurrentRun.Meta.Rng = new System.Random(seed);
                CurrentRun.Meta.GameMode = new GameModeNukropolis();
                CurrentRun.Meta.PrestigeLevel = prestige;
                CurrentRun.Meta.CurrentJourney = Nukropolis.GenerateNukropolis(CurrentRun.Meta.Rng);
            }));
            Timeline.Instance.QueueAction(new BeginDungeonRunTask(heroClass));

            if (skipMap)
            {
                Timeline.Instance.QueueAction(new ActionTask(() => DungeonUtil.BeginTasks()));
            }
            else
            {
                CoroutineHandler.Instance.StartCoroutine(LocationUtil.StartShowMap());
            }

            return Ok(new
            {
                ok = true,
                seed,
                hero = heroClass.ToString(),
                prestige,
                heroLevel = HeroUtil.GetLevelForHero(heroClass),
                skipMap
            });
        }

        public static string ExecuteAction(string body)
        {
            if (string.IsNullOrWhiteSpace(body))
            {
                return Err("Empty request body");
            }

            var req = JObject.Parse(body);
            string actionType = req.Value<string>("type");
            if (string.IsNullOrEmpty(actionType))
            {
                return Err("Missing 'type' field");
            }

            string phase = StateSerializer.GetUiPhase();
            if (StateSerializer.IsBusy(phase))
            {
                return Err($"Game is busy (phase={phase})");
            }

            var top = UiStackManager.Peek("main");

            switch (phase)
            {
                case "IntroAnimation":
                    if (actionType != "dismiss_modal") return Err($"Invalid action '{actionType}' for phase '{phase}'");
                    UnityEngine.Object.FindObjectOfType<IntroScene>()?.SkipIntro();
                    return Ok(new { ok = true, action = req });

                case "TutorialPrompt":
                    if (actionType != "dismiss_modal") return Err($"Invalid action '{actionType}' for phase '{phase}'");
                    if (!(UiStackManager.Peek("tutorial") is Tutorials.Tutorial tut)) return Err("No active tutorial on stack");
                    tut.Continue();
                    return Ok(new { ok = true, action = req });

                case "VictoryCutsceneDialog":
                    if (actionType != "dismiss_modal") return Err($"Invalid action '{actionType}' for phase '{phase}'");
                    var sd = UnityEngine.Object.FindObjectOfType<StandaloneDialog>();
                    if (sd == null || !sd.IsBlocking) return Err("No blocking StandaloneDialog");
                    sd.OnPointerClick(null);
                    return Ok(new { ok = true, action = req });

                case "NotesPopup":
                case "BossIntro":
                case "PrestigeUnlocked":
                case "InspectTile":
                    if (actionType != "dismiss_modal") return Err($"Invalid action '{actionType}' for phase '{phase}'");
                    UiStackManager.Pop("main");
                    return Ok(new { ok = true, action = req });

                case "ConfirmDialog":
                {
                    if (!(top is AreYouSureDialog ays)) return Err("No AreYouSureDialog on top");
                    if (actionType == "confirm_dialog")
                    {
                        ays.BottomBar.OkButton.onClick.Invoke();
                        return Ok(new { ok = true, action = req });
                    }
                    if (actionType == "cancel_dialog")
                    {
                        ays.BottomBar.CancelButton.onClick.Invoke();
                        return Ok(new { ok = true, action = req });
                    }
                    return Err($"Invalid action '{actionType}' for phase '{phase}'");
                }

                case "ActiveDungeonBoard":
                    return ExecuteBoardAction(actionType, req, phase);

                case "BoardTileAcquireOrDiscard":
                    return ExecuteBoardTileModalAction(actionType, req, phase);

                case "ReplaceBeltTile":
                    return ExecuteReplaceBeltAction(actionType, req, top as ReplaceTileScreen, phase);

                case "BoardTargeting":
                    return ExecuteTargetingAction(actionType, req, phase);

                case "BoardBeltConfirm":
                    return ExecuteBeltConfirmAction(actionType, req, phase);

                case "ActiveBattle":
                    return ExecuteBattleAction(actionType, req, top as BattleScene, phase);

                case "DungeonCompleteBanner":
                    if (actionType != "confirm_dungeon_complete") return Err($"Invalid action '{actionType}' for phase '{phase}'");
                    if (!(top is DungeonCompletionView dcv) || dcv.OkCancelBar == null) return Err("DungeonCompletionView not ready");
                    dcv.OkCancelBar.OkButton.onClick.Invoke();
                    return Ok(new { ok = true, action = req });

                case "PostDungeonRewardHub":
                    return ExecutePostDungeonHubAction(actionType, req, top as SelectRewardOverviewDialog, phase);

                case "MintBoxReward":
                    return ExecuteMintBoxAction(actionType, req, top as TreasureScene, phase);

                case "CardDraft":
                    return ExecuteDraftAction(actionType, req, top as DraftScreen, phase);

                case "PerkSelection":
                    return ExecutePerkAction(actionType, req, top as TraitSelectionScreen, phase);

                case "BetweenDungeonHub":
                    return ExecuteBetweenDungeonAction(actionType, req, phase);

                case "Shop":
                    return ExecuteShopAction(actionType, req, top as ShopBox, phase);

                case "ShopBuyConfirm":
                    return ExecuteShopBuyConfirmAction(actionType, req, top as BuyItemView, phase);

                case "DeckView":
                    return ExecuteDeckViewAction(actionType, req, top as DeckBox, phase);

                case "JourneyMap":
                {
                    if (actionType != "enter_dungeon") return Err($"Invalid action '{actionType}' for phase '{phase}'");
                    var map = UnityEngine.Object.FindObjectOfType<NavigableMap>();
                    if (map?.OnContinueAction == null) return Err("NavigableMap not ready");
                    map.OnContinueAction.Invoke();
                    return Ok(new { ok = true, action = req });
                }

                case "RunOverDefeat":
                case "RunOverVictory":
                {
                    if (actionType != "continue_run_over") return Err($"Invalid action '{actionType}' for phase '{phase}'");
                    var ds = UnityEngine.Object.FindObjectOfType<DefeatScreen>();
                    if (ds?.OkCancelBottomBar == null) return Err("DefeatScreen bottom bar not ready");
                    ds.OkCancelBottomBar.OkButton.onClick.Invoke();
                    return Ok(new { ok = true, action = req });
                }

                case "RunSummary":
                {
                    if (!(top is SummaryScreen ss)) return Err("SummaryScreen not on top");
                    if (actionType == "retry_run")
                    {
                        if (!ss.ShowRetry || ss._BottomBar == null || !ss._BottomBar.OkButton.gameObject.activeInHierarchy)
                        {
                            return Err("Retry not available on this summary screen");
                        }
                        ss._BottomBar.OkButton.onClick.Invoke();
                        return Ok(new { ok = true, action = req });
                    }
                    if (actionType == "return_to_menu")
                    {
                        if (ss._BottomBar != null)
                        {
                            ss._BottomBar.CancelButton.onClick.Invoke();
                        }
                        else
                        {
                            UiStackManager.Pop("main");
                        }
                        return Ok(new { ok = true, action = req });
                    }
                    return Err($"Invalid action '{actionType}' for phase '{phase}'");
                }

                default:
                    return Err($"No actions supported in phase '{phase}'");
            }
        }

        private static string ExecuteBoardAction(string actionType, JObject req, string phase)
        {
            var d = CurrentRun.Dungeon;
            if (d == null) return Err("No active dungeon");

            if (actionType == "select_board")
            {
                if (!req.TryGetValue("slot", out var slotTok)) return Err("Missing 'slot'");
                int slot = slotTok.Value<int>();
                if (slot < 0 || slot >= 9 || d.Board?.Tiles == null || slot >= d.Board.Tiles.Count)
                {
                    return Err($"Board slot {slot} out of range");
                }
                if (DungeonUtil.IsCurrentDungeonCompleted() && d.CurrentTutorial == null)
                {
                    return Err("Dungeon already completed");
                }
                var tile = d.Board.Tiles[slot];
                if (tile == null) return Err($"Board slot {slot} is empty");
                if (tile.IsFinished) return Err($"Board tile in slot {slot} is finished");
                if (!tile.IsSelectable) return Err($"Board tile in slot {slot} is not selectable");
                if (tile.View != null && tile.View.gameObject.GetComponent<Defended>() != null)
                {
                    return Err($"Board tile in slot {slot} is defended");
                }

                if (!(tile is Monster))
                {
                    BeltUtil.HideCompanionBelt();
                    Sounds.PlaySound(Sounds.TILE_TAP);
                }

                var behavior = tile.View?.gameObject.GetComponent<SelectTileOnBoardBehavior>();
                bool queued = Timeline.Instance.QueueAction(new SelectTileOnBoardTask(tile.View, d.Board));
                if (behavior != null)
                {
                    behavior.IsClickEnabled = !queued;
                }
                return Ok(new { ok = true, action = req });
            }

            if (actionType == "toggle_belt")
            {
                return ExecuteToggleBelt(req, d);
            }

            return Err($"Invalid action '{actionType}' for phase '{phase}'");
        }

        private static string ExecuteToggleBelt(JObject req, DungeonState d)
        {
            if (!req.TryGetValue("slot", out var slotTok)) return Err("Missing 'slot'");
            int slot = slotTok.Value<int>();
            var belt = StateSerializer.GetCurrentBelt();
            if (belt?.Tiles == null || slot < 0 || slot >= belt.Tiles.Length)
            {
                return Err($"Belt slot {slot} out of range");
            }
            var tile = belt.Tiles[slot];
            if (tile == null) return Err($"Belt slot {slot} is empty");

            bool isSelected = belt.IsTileSelected(tile);
            if (!isSelected && !BeltUtil.CanActivateTile(d.Hero, tile, belt))
            {
                return Err($"Belt tile in slot {slot} cannot be activated");
            }

            Timeline.Instance.QueueAction(new SelectTileInBeltTask(tile, belt));
            return Ok(new { ok = true, action = req });
        }

        private static string ExecuteBoardTileModalAction(string actionType, JObject req, string phase)
        {
            var bar = ViewLocator.Instance?.AcquireTileBar;
            if (bar == null || !bar.gameObject.activeInHierarchy) return Err("AcquireTileBar not active");

            if (actionType == "acquire_tile")
            {
                if (!StateSerializer.CanAcquireBoardTile(bar))
                {
                    return Err("Cannot acquire selected board tile");
                }
                bar.TakeButton.onClick.Invoke();
                return Ok(new { ok = true, action = req });
            }

            if (actionType == "discard_tile")
            {
                if (bar.SelectedTile == null || !bar.SelectedTile.IsDiscardable
                    || bar.TrashButton == null || !bar.TrashButton.gameObject.activeInHierarchy || !bar.TrashButton.interactable)
                {
                    return Err("Cannot discard selected board tile");
                }
                bar.TrashButton.onClick.Invoke();
                return Ok(new { ok = true, action = req });
            }

            if (actionType == "cancel_tile")
            {
                UiStackManager.Pop("main");
                return Ok(new { ok = true, action = req });
            }

            return Err($"Invalid action '{actionType}' for phase '{phase}'");
        }

        private static string ExecuteReplaceBeltAction(string actionType, JObject req, ReplaceTileScreen rts, string phase)
        {
            if (rts == null) return Err("ReplaceTileScreen not on top");
            var belt = CurrentRun.Dungeon?.Belt;
            if (belt == null) return Err("No belt");

            if (actionType == "replace_belt")
            {
                if (!req.TryGetValue("slot", out var slotTok)) return Err("Missing 'slot'");
                int slot = slotTok.Value<int>();
                if (slot < 0 || slot >= belt.Tiles.Length) return Err($"Belt slot {slot} out of range");
                var tile = belt.Tiles[slot];
                if (tile == null) return Err($"Belt slot {slot} is empty");
                if (!tile.IsReplaceable) return Err($"Belt tile in slot {slot} is not replaceable");

                SelectTileInBeltTask.Execute(tile, belt, false);
                RemoveTileInBeltTask.Execute(belt, slot);
                Effect.NotifyTileReplacedInInventory(tile);
                rts.Dismiss();
                return Ok(new { ok = true, action = req });
            }

            if (actionType == "cancel_replace")
            {
                if (rts.AcquiredTile != null && !rts.AcquiredTile.IsReplaceable)
                {
                    return Err("Acquired tile is not replaceable/cancellable");
                }
                Sounds.PlaySound(Sounds.TILE_PUT_DOWN);
                rts.Dismiss();
                return Ok(new { ok = true, action = req });
            }

            return Err($"Invalid action '{actionType}' for phase '{phase}'");
        }

        private static string ExecuteTargetingAction(string actionType, JObject req, string phase)
        {
            var d = CurrentRun.Dungeon;
            var belt = StateSerializer.GetCurrentBelt();
            if (d == null || belt == null) return Err("No active dungeon/belt");

            var sourceTile = belt.SafeActiveTiles().Find(t => t != null && t.RequiresTarget);
            if (sourceTile == null) return Err("No active targeting belt tile");

            if (actionType == "target_board")
            {
                if (!req.TryGetValue("slot", out var slotTok)) return Err("Missing 'slot'");
                int slot = slotTok.Value<int>();
                if (slot < 0 || slot >= 9 || d.Board?.Tiles == null || slot >= d.Board.Tiles.Count)
                {
                    return Err($"Board slot {slot} out of range");
                }
                var target = d.Board.Tiles[slot];
                if (target == null || !sourceTile.GetValidTargets().Contains(target))
                {
                    return Err($"Board slot {slot} is not a valid target");
                }
                var tb = target.View?.gameObject.GetComponent<TileTargetBehavior>();
                if (tb == null) return Err($"Board slot {slot} has no TileTargetBehavior");
                tb.OnPointerUp(null);
                return Ok(new { ok = true, action = req });
            }

            if (actionType == "target_belt")
            {
                if (!req.TryGetValue("slot", out var slotTok)) return Err("Missing 'slot'");
                int slot = slotTok.Value<int>();
                if (belt.Tiles == null || slot < 0 || slot >= belt.Tiles.Length)
                {
                    return Err($"Belt slot {slot} out of range");
                }
                var target = belt.Tiles[slot];
                if (target == null || !sourceTile.GetValidTargets().Contains(target))
                {
                    return Err($"Belt slot {slot} is not a valid target");
                }
                var tb = target.View?.gameObject.GetComponent<TileTargetBehavior>();
                if (tb == null) return Err($"Belt slot {slot} has no TileTargetBehavior");
                tb.OnPointerUp(null);
                return Ok(new { ok = true, action = req });
            }

            if (actionType == "cancel_target")
            {
                if (!req.TryGetValue("slot", out var slotTok)) return Err("Missing 'slot'");
                int slot = slotTok.Value<int>();
                if (belt.Tiles == null || slot < 0 || slot >= belt.Tiles.Length)
                {
                    return Err($"Belt slot {slot} out of range");
                }
                var tile = belt.Tiles[slot];
                if (tile == null || !belt.IsTileSelected(tile) || !tile.RequiresTarget)
                {
                    return Err($"Belt slot {slot} is not an active targeting tile");
                }
                Timeline.Instance.QueueAction(new SelectTileInBeltTask(tile, belt, false));
                return Ok(new { ok = true, action = req });
            }

            return Err($"Invalid action '{actionType}' for phase '{phase}'");
        }

        private static string ExecuteBeltConfirmAction(string actionType, JObject req, string phase)
        {
            var belt = StateSerializer.GetCurrentBelt();
            if (belt?.Tiles == null) return Err("No active belt");

            if (actionType == "confirm_belt")
            {
                if (!req.TryGetValue("slot", out var slotTok)) return Err("Missing 'slot'");
                int slot = slotTok.Value<int>();
                if (slot < 0 || slot >= belt.Tiles.Length) return Err($"Belt slot {slot} out of range");
                var tile = belt.Tiles[slot];
                if (tile == null || !belt.IsTileSelected(tile)) return Err($"Belt slot {slot} is not active");
                var btn = StateSerializer.GetActiveConfirmButton(tile);
                if (btn == null) return Err($"Belt slot {slot} has no active confirm button");
                if (!StateSerializer.CanConfirmBeltTile(tile))
                {
                    return Err($"Belt slot {slot} cannot be confirmed (insufficient health or gold)");
                }
                btn.onClick.Invoke();
                return Ok(new { ok = true, action = req });
            }

            if (actionType == "cancel_belt_confirm")
            {
                if (!req.TryGetValue("slot", out var slotTok)) return Err("Missing 'slot'");
                int slot = slotTok.Value<int>();
                if (slot < 0 || slot >= belt.Tiles.Length) return Err($"Belt slot {slot} out of range");
                var tile = belt.Tiles[slot];
                if (tile == null || !belt.IsTileSelected(tile) || StateSerializer.GetActiveConfirmButton(tile) == null)
                {
                    return Err($"Belt slot {slot} has no active confirmation to cancel");
                }
                Timeline.Instance.QueueAction(new SelectTileInBeltTask(tile, belt, false));
                return Ok(new { ok = true, action = req });
            }

            return Err($"Invalid action '{actionType}' for phase '{phase}'");
        }

        private static string ExecuteBattleAction(string actionType, JObject req, BattleScene bs, string phase)
        {
            var d = CurrentRun.Dungeon;
            if (bs == null || d?.Battle == null || d.Hero == null) return Err("No active battle");
            if (d.Hero.Hp == null || d.Hero.Hp.Current <= 0
                || d.Battle.Monster == null
                || d.Battle.Monster.Hp == null
                || d.Battle.Monster.Hp.Current <= 0
                || d.Battle.Monster.IsFinished
                || !d.Battle.ShouldContinueBattle
                || d.Battle.IsFleeing)
            {
                return Err("Battle is ending or unit is dead");
            }

            if (actionType == "attack")
            {
                if (Timeline.Instance.QueuedTasksOfType(typeof(AttackEnemyTask)).Count > 0
                    || Timeline.Instance.QueuedTasksOfType(typeof(FleeBattleTask)).Count > 0
                    || d.Battle.IsFleeing)
                {
                    return Err("Battle action already queued");
                }
                bs.FightButton?.GetComponent<FightButton>()?.PlaySounds();
                d.Battle.Monster.View.RightActionSelected();
                return Ok(new { ok = true, action = req });
            }

            if (actionType == "cancel_battle")
            {
                if (d.Battle.HasHeroAttackedAtLeastOnce)
                {
                    return Err("Cannot cancel battle after hero has attacked; use flee_battle");
                }
                var btn = bs.CancelButton?.GetComponentInChildren<Button>();
                if (btn != null)
                {
                    btn.onClick.Invoke();
                }
                else
                {
                    UiStackManager.Pop("main");
                }
                return Ok(new { ok = true, action = req });
            }

            if (actionType == "flee_battle")
            {
                if (!d.Battle.HasHeroAttackedAtLeastOnce)
                {
                    return Err("Cannot flee before attacking; use cancel_battle");
                }
                if (d.Battle.IsFleeing) return Err("Already fleeing");
                var btn = bs.FleeButton?.GetComponentInChildren<Button>();
                if (btn == null) return Err("FleeButton missing");
                btn.onClick.Invoke();
                return Ok(new { ok = true, action = req });
            }

            if (actionType == "toggle_belt")
            {
                return ExecuteToggleBelt(req, d);
            }

            if (actionType == "confirm_belt")
            {
                return ExecuteBeltConfirmAction(actionType, req, phase);
            }

            return Err($"Invalid action '{actionType}' for phase '{phase}'");
        }

        private static string ExecutePostDungeonHubAction(string actionType, JObject req, SelectRewardOverviewDialog srod, string phase)
        {
            if (srod == null) return Err("SelectRewardOverviewDialog not on top");

            if (actionType == "open_treasure")
            {
                if (srod.selectTreasureWidget == null || !srod.selectTreasureWidget.transform.parent.gameObject.activeInHierarchy)
                {
                    return Err("No treasure reward available");
                }
                srod.selectTreasureWidget.clickMonitor.OnClickAction?.Invoke();
                return Ok(new { ok = true, action = req });
            }

            if (actionType == "open_perk")
            {
                if (srod.selectPerkWidget == null || !srod.selectPerkWidget.transform.parent.gameObject.activeInHierarchy)
                {
                    return Err("No perk reward available");
                }
                srod.selectPerkWidget.clickMonitor.OnClickAction?.Invoke();
                return Ok(new { ok = true, action = req });
            }

            return Err($"Invalid action '{actionType}' for phase '{phase}'");
        }

        private static string ExecuteMintBoxAction(string actionType, JObject req, TreasureScene ts, string phase)
        {
            if (ts == null) return Err("TreasureScene not on top");

            if (actionType == "pick_treasure")
            {
                if (!req.TryGetValue("index", out var idxTok)) return Err("Missing 'index'");
                int index = idxTok.Value<int>();
                int maxValid = Math.Min(ts.Contents?.Count ?? 0, StateSerializer.GetMintBoxSelectionCount());
                if (index < 0 || index >= maxValid)
                {
                    return Err($"Treasure index {index} out of valid range [0..{maxValid - 1}]");
                }
                InvokePrivate(ts, "SelectTileInSlot", index, false);
                SetPrivateField(ts, "_selectedTileIndex", index);
                InvokePrivate(ts, "Ok");
                return Ok(new { ok = true, action = req });
            }

            if (actionType == "skip_treasure")
            {
                InvokePrivate(ts, "Cancel");
                return Ok(new { ok = true, action = req });
            }

            return Err($"Invalid action '{actionType}' for phase '{phase}'");
        }

        private static string ExecuteDraftAction(string actionType, JObject req, DraftScreen ds, string phase)
        {
            if (ds == null) return Err("DraftScreen not on top");

            if (actionType == "pick_draft")
            {
                if (!req.TryGetValue("index", out var idxTok)) return Err("Missing 'index'");
                int index = idxTok.Value<int>();
                int count = ds.DraftModel?.Tiles?.Count ?? 0;
                if (index < 0 || index >= count)
                {
                    return Err($"Draft index {index} out of range [0..{count - 1}]");
                }
                ds.SelectTileInSlot(index);
                InvokePrivate(ds, "TakeSelectedTile");
                return Ok(new { ok = true, action = req });
            }

            if (actionType == "skip_draft")
            {
                UiStackManager.Pop("main");
                ds.Dismiss();
                return Ok(new { ok = true, action = req });
            }

            return Err($"Invalid action '{actionType}' for phase '{phase}'");
        }

        private static string ExecutePerkAction(string actionType, JObject req, TraitSelectionScreen tss, string phase)
        {
            if (tss == null) return Err("TraitSelectionScreen not on top");

            if (actionType == "pick_perk")
            {
                if (!req.TryGetValue("index", out var idxTok)) return Err("Missing 'index'");
                int index = idxTok.Value<int>();
                int maxValid = Math.Min(tss.Data?.Traits?.Count ?? 0, StateSerializer.GetPerkSelectionCount());
                if (index < 0 || index >= maxValid)
                {
                    return Err($"Perk index {index} out of valid range [0..{maxValid - 1}]");
                }
                SetPrivateField(tss, "_selectedItemIndex", index);
                tss.Continue();
                return Ok(new { ok = true, action = req });
            }

            if (actionType == "skip_perk")
            {
                InvokePrivate(tss, "Cancel");
                return Ok(new { ok = true, action = req });
            }

            return Err($"Invalid action '{actionType}' for phase '{phase}'");
        }

        private static string ExecuteBetweenDungeonAction(string actionType, JObject req, string phase)
        {
            var bar = ViewLocator.Instance?.UpgradeBottomBarView;
            if (bar == null) return Err("UpgradeBottomBarView not available");

            if (actionType == "continue_journey")
            {
                if (CurrentRun.Meta?.Hero == null || CurrentRun.Meta.HeroDeck == null
                    || !HeroUtil.IsDeckValid(CurrentRun.Meta.Hero, CurrentRun.Meta.HeroDeck))
                {
                    return Err("Deck exceeds maximum size");
                }
                bar.GoContinue();
                return Ok(new { ok = true, action = req });
            }

            if (actionType == "open_shop")
            {
                if (bar.ShopButton != null && !bar.ShopButton.gameObject.activeInHierarchy)
                {
                    return Err("Shop is disabled");
                }
                bar.GoShop();
                return Ok(new { ok = true, action = req });
            }

            if (actionType == "open_deck")
            {
                if (bar.DeckButton != null && !bar.DeckButton.gameObject.activeInHierarchy)
                {
                    return Err("Deck view is disabled");
                }
                bar.GoDeck();
                return Ok(new { ok = true, action = req });
            }

            return Err($"Invalid action '{actionType}' for phase '{phase}'");
        }

        private static string ExecuteShopAction(string actionType, JObject req, ShopBox sb, string phase)
        {
            if (sb?.Data == null) return Err("ShopBox not on top");
            int gems = CurrentRun.Meta?.Gems ?? 0;

            if (actionType == "shop_buy")
            {
                if (!req.TryGetValue("index", out var idxTok)) return Err("Missing 'index'");
                int index = idxTok.Value<int>();
                if (index < 0 || index >= sb.Data.Items.Count) return Err($"Shop index {index} out of range");
                var item = sb.Data.Items[index];
                if (item == null) return Err($"Shop slot {index} is already sold");
                if (gems < item.GetCost()) return Err($"Not enough gems ({gems} < {item.GetCost()})");
                if (sb.Items == null || index >= sb.Items.Count || sb.Items[index] == null)
                {
                    return Err($"Shop item view {index} not ready");
                }
                var behavior = sb.Items[index].GetComponent<BuyItemBehavior>();
                if (behavior == null || behavior.Bubble == null)
                {
                    return Err($"Shop item {index} bubble not ready");
                }

                SetPrivateField(sb, "_selectedItemIndex", index);
                Sounds.PlaySound(Sounds.SHOP_ITEM_TAP);
                if (sb.Bubbles != null && index < sb.Bubbles.Count)
                {
                    sb.Bubbles[index]?.Dismiss();
                }
                var biv = BuyItemView.Create().Show(sb.Items[index], item);
                BuyItemView.OnFinishHandler onFinished = null;
                onFinished = () =>
                {
                    biv.Finished -= onFinished;
                    InvokePrivate(sb, "Handle_BuyItemFinished");
                };
                biv.Finished += onFinished;
                return Ok(new { ok = true, action = req });
            }

            if (actionType == "shop_reroll")
            {
                if (gems < ShopUtil.RerollCost)
                {
                    return Err($"Not enough gems to reroll ({gems} < {ShopUtil.RerollCost})");
                }
                InvokePrivate(sb, "Reroll");
                return Ok(new { ok = true, action = req });
            }

            if (actionType == "close_shop")
            {
                UiStackManager.Pop("main");
                return Ok(new { ok = true, action = req });
            }

            return Err($"Invalid action '{actionType}' for phase '{phase}'");
        }

        private static string ExecuteShopBuyConfirmAction(string actionType, JObject req, BuyItemView biv, string phase)
        {
            if (biv == null) return Err("BuyItemView not on top");

            if (actionType == "confirm_shop_buy")
            {
                var item = StateSerializer.GetPrivateField<BuyableItem>(biv, "_item");
                int gems = CurrentRun.Meta?.Gems ?? 0;
                if (item == null) return Err("No selected shop item");
                if (gems < item.GetCost()) return Err($"Not enough gems ({gems} < {item.GetCost()})");
                var okBar = StateSerializer.GetPrivateField<OkCancelBottomBar>(biv, "_okBar");
                if (okBar?.OkButton != null)
                {
                    okBar.OkButton.onClick.Invoke();
                }
                else
                {
                    InvokePrivate(biv, "TryBuyCurrentItem");
                }
                return Ok(new { ok = true, action = req });
            }

            if (actionType == "cancel_shop_buy")
            {
                var okBar = StateSerializer.GetPrivateField<OkCancelBottomBar>(biv, "_okBar");
                if (okBar?.CancelButton != null)
                {
                    okBar.CancelButton.onClick.Invoke();
                }
                else
                {
                    UiStackManager.Pop("main");
                }
                return Ok(new { ok = true, action = req });
            }

            return Err($"Invalid action '{actionType}' for phase '{phase}'");
        }

        private static string ExecuteDeckViewAction(string actionType, JObject req, DeckBox db, string phase)
        {
            if (db == null) return Err("DeckBox not on top");

            if (actionType == "deck_trash")
            {
                if (CurrentRun.Meta == null) return Err("No active run");
                bool modifiable = GlobalProvider.Provider.Meta?.CustomModifiers?.IsDeckModifiable ?? true;
                if (!modifiable) return Err("Deck is not modifiable");
                if (!req.TryGetValue("index", out var idxTok)) return Err("Missing 'index'");
                int index = idxTok.Value<int>();
                if (db.TileViews == null || index < 0 || index >= db.TileViews.Count)
                {
                    return Err($"Deck index {index} out of range");
                }

                var tv = db.TileViews[index];
                var tile = tv?.Data;
                if (tile == null) return Err($"Deck card at {index} is null");
                if (tile.IsCurse && CurrentRun.Meta.Gems < ShopUtil.CurseRemovalCost)
                {
                    return Err($"Not enough gems to remove curse ({CurrentRun.Meta.Gems} < {ShopUtil.CurseRemovalCost})");
                }

                Sounds.PlaySound(Sounds.DECK_TILE_TRASH);
                Sounds.PlayKrumitVo(Sounds.Krumit.VO_DISCARD_TILE);
                if (tile.IsCurse)
                {
                    CurrentRun.Meta.UpdateGems(-ShopUtil.CurseRemovalCost);
                }
                else
                {
                    CurrentRun.Meta.UpdateGems(ShopUtil.BaseGemsFromTrash);
                }
                Sounds.PlaySound(Sounds.BUY_ITEM_IN_SHOP);

                Injector.HeroDeck.RemoveCard(tile);
                db.TileViews.Remove(tv);
                tv.gameObject.SetActive(false);
                db.RecalculateAndUpdateTilePositions();
                Singleton<Storage>.Instance?.ActiveSave?.Save();
                db.Sync();
                return Ok(new { ok = true, action = req });
            }

            if (actionType == "close_deck")
            {
                UiStackManager.Pop("main");
                return Ok(new { ok = true, action = req });
            }

            return Err($"Invalid action '{actionType}' for phase '{phase}'");
        }
    }
}
