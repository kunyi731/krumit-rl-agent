using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using Code.dungeon;
using Code.dungeon.ui;
using DG.Tweening;
using Newtonsoft.Json;
using UnityEngine;
using UnityEngine.UI;

namespace KrumitBridge
{
    public static class StateSerializer
    {
        private static readonly BindingFlags PrivateFlags =
            BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public;

        private static readonly HashSet<string> TimelineBlockingModalPhases = new HashSet<string>
        {
            "TutorialPrompt",
            "VictoryCutsceneDialog",
            "NotesPopup",
            "ConfirmDialog",
            "BossIntro",
            "PrestigeUnlocked",
            "DungeonCompleteBanner",
            "PostDungeonRewardHub",
            "MintBoxReward",
            "PerkSelection",
            "CardDraft",
            "ReplaceBeltTile",
            "JourneyMap"
        };

        private static readonly HashSet<string> GameplayBoardOrBattlePhases = new HashSet<string>
        {
            "ActiveDungeonBoard",
            "ActiveBattle",
            "BoardTargeting",
            "BoardBeltConfirm",
            "BoardTileAcquireOrDiscard",
            "Unknown"
        };

        internal static T GetPrivateField<T>(object obj, string fieldName)
        {
            if (obj == null) return default;
            var field = obj.GetType().GetField(fieldName, PrivateFlags);
            if (field == null) return default;
            object val = field.GetValue(obj);
            return val is T typed ? typed : default;
        }

        internal static Belt GetCurrentBelt()
        {
            return BeltManager.Instance?.CurrentBelt ?? CurrentRun.Dungeon?.Belt;
        }

        internal static SubDungeon GetSafeCurrentDungeon()
        {
            var meta = CurrentRun.Meta;
            if (meta?.CurrentJourney?.Dungeons == null) return null;
            int idx = meta.CurrentDungeonIndex;
            if (idx < 0 || idx >= meta.CurrentJourney.Dungeons.Count) return null;
            return meta.CurrentJourney.Dungeons[idx];
        }

        internal static Button GetActiveConfirmButton(Tile tile)
        {
            if (tile?.View == null || tile.View.gameObject == null) return null;
            var buttons = tile.View.gameObject.GetComponentsInChildren<Button>(false);
            foreach (var btn in buttons)
            {
                if (btn != null && btn.gameObject.activeInHierarchy && btn.interactable)
                {
                    return btn;
                }
            }
            return null;
        }

        internal static bool CanConfirmBeltTile(Tile tile)
        {
            if (tile == null || CurrentRun.Dungeon?.Hero?.Hp == null) return false;
            foreach (var effect in tile.EffectsReadOnly)
            {
                if (effect is RequireConfirmationWithHealthCost hc)
                {
                    var provider = GetPrivateField<ValueProvider.IProvidesValue<int>>(hc, "_healthCost");
                    int cost = Mathf.Max(0, provider?.Value ?? 0);
                    if (CurrentRun.Dungeon.Hero.Hp.Current <= cost)
                    {
                        return false;
                    }
                }
                else if (effect is Code.dungeon.effects.RequireConfirmationWithGoldCost gc)
                {
                    var provider = GetPrivateField<ValueProvider.IProvidesValue<int>>(gc, "_goldCost");
                    int cost = Mathf.Max(0, provider?.Value ?? 0);
                    if (CurrentRun.Dungeon.Gold < cost)
                    {
                        return false;
                    }
                }
            }
            return true;
        }

        internal static bool HasAnyTargetBehavior()
        {
            var dungeon = CurrentRun.Dungeon;
            if (dungeon != null)
            {
                if (dungeon.Board?.Tiles != null)
                {
                    foreach (var t in dungeon.Board.Tiles)
                    {
                        if (t?.View != null && t.View.gameObject.GetComponent<TileTargetBehavior>() != null)
                        {
                            return true;
                        }
                    }
                }
                var belt = GetCurrentBelt();
                if (belt?.Tiles != null)
                {
                    foreach (var t in belt.Tiles)
                    {
                        if (t?.View != null && t.View.gameObject.GetComponent<TileTargetBehavior>() != null)
                        {
                            return true;
                        }
                    }
                }
            }
            var found = UnityEngine.Object.FindObjectOfType<TileTargetBehavior>();
            return found != null && found.gameObject.activeInHierarchy;
        }

        public static string GetUiPhase()
        {
            if (UiStackManager.GetDepth("tutorial") > 0)
            {
                return "TutorialPrompt";
            }

            var standalone = UnityEngine.Object.FindObjectOfType<StandaloneDialog>();
            if (standalone != null && standalone.gameObject.activeInHierarchy && standalone.IsBlocking)
            {
                return "VictoryCutsceneDialog";
            }

            var top = UiStackManager.Peek("main");
            if (top != null)
            {
                if (top is SettingsDialog) return "Settings";
                if (top is AreYouSureDialog) return "ConfirmDialog";
                if (top is KrumitsNotes) return "NotesPopup";
                if (top is DeckBox) return "DeckView";
                if (top is BossIntroScene) return "BossIntro";
                if (top is NewPrestigeLevelDialog) return "PrestigeUnlocked";
                if (top is ReplaceTileScreen) return "ReplaceBeltTile";
                if (top is BuyItemView) return "ShopBuyConfirm";
                if (top is SelectItemScreen)
                {
                    bool hasAcquireBar = ViewLocator.Instance?.AcquireTileBar != null
                        && ViewLocator.Instance.AcquireTileBar.gameObject.activeInHierarchy;
                    return hasAcquireBar ? "BoardTileAcquireOrDiscard" : "InspectTile";
                }
                if (top is SummaryScreen) return "RunSummary";
                if (top is ChooseModeDialog) return "ModeSelect";
                if (top is SelectHeroScene) return "HeroSelect";
                if (top is ConfirmHeroScreen) return "HeroConfirm";
                if (top is DungeonCompletionView) return "DungeonCompleteBanner";
                if (top is SelectRewardOverviewDialog) return "PostDungeonRewardHub";
                if (top is TreasureScene) return "MintBoxReward";
                if (top is DraftScreen) return "CardDraft";
                if (top is TraitSelectionScreen) return "PerkSelection";
                if (top is ShopBox) return "Shop";
                if (top is NextDungeonPreview) return "BetweenDungeonHub";
                if (top is BattleScene) return "ActiveBattle";
            }

            var defeatScreen = UnityEngine.Object.FindObjectOfType<DefeatScreen>();
            if (defeatScreen != null && defeatScreen.gameObject.activeInHierarchy)
            {
                return CurrentRun.Meta?.IsVictory == true ? "RunOverVictory" : "RunOverDefeat";
            }

            var map = UnityEngine.Object.FindObjectOfType<NavigableMap>();
            if (map != null && map.gameObject.activeInHierarchy)
            {
                return "JourneyMap";
            }

            var mainMenu = UnityEngine.Object.FindObjectOfType<MainMenuButtons>();
            if (mainMenu != null && mainMenu.gameObject.activeInHierarchy)
            {
                return "MainMenu";
            }

            var intro = UnityEngine.Object.FindObjectOfType<IntroScene>();
            if (intro != null && intro.gameObject.activeInHierarchy)
            {
                return "IntroAnimation";
            }

            if (CurrentRun.Dungeon != null && CurrentRun.Dungeon.Battle == null)
            {
                var belt = GetCurrentBelt();
                if (belt?.Tiles != null)
                {
                    var activeTiles = belt.SafeActiveTiles();
                    if (activeTiles.Any(t => t != null && t.RequiresTarget) && HasAnyTargetBehavior())
                    {
                        return "BoardTargeting";
                    }
                    if (activeTiles.Any(t => t != null && GetActiveConfirmButton(t) != null))
                    {
                        return "BoardBeltConfirm";
                    }
                }
                return "ActiveDungeonBoard";
            }

            return "Unknown";
        }

        public static bool IsBusy(string phase = null)
        {
            phase ??= GetUiPhase();

            if (!TimelineBlockingModalPhases.Contains(phase) && Timeline.Instance.QueuedEventCount() > 0)
            {
                return true;
            }

            if (GameplayBoardOrBattlePhases.Contains(phase))
            {
                if (CurrentRun.Meta != null && CurrentRun.Meta.Hero == null)
                {
                    return true;
                }

                if (CurrentRun.Dungeon != null)
                {
                    if (!CurrentRun.Dungeon.AreInitialTasksCompleted
                        || CurrentRun.Dungeon.Hero == null
                        || CurrentRun.Dungeon.Board == null
                        || CurrentRun.Dungeon.Belt == null)
                    {
                        return true;
                    }
                }
            }

            var top = UiStackManager.Peek("main");

            if (top is KrumitsNotes kn)
            {
                if (kn.OkBar == null || !kn.OkBar.gameObject.activeInHierarchy)
                {
                    return true;
                }
            }

            if (top is AreYouSureDialog ays)
            {
                if (ays.BottomBar == null || ays.BottomBar.OkButton == null || !ays.BottomBar.OkButton.gameObject.activeInHierarchy)
                {
                    return true;
                }
            }

            if (top is ReplaceTileScreen rts)
            {
                if (rts.AcquiredTile == null)
                {
                    return true;
                }
            }

            if (top is TraitSelectionScreen tss)
            {
                if (tss.Rows == null || tss.Rows.childCount == 0)
                {
                    return true;
                }
            }

            if (top is BattleScene bs)
            {
                var battle = CurrentRun.Dungeon?.Battle;
                var hero = CurrentRun.Dungeon?.Hero;
                if (!bs.isIntroAnimationCompleted
                    || battle == null
                    || battle.Monster == null
                    || battle.Monster.Hp == null
                    || battle.Monster.Hp.Current <= 0
                    || battle.Monster.IsFinished
                    || hero == null
                    || hero.Hp == null
                    || hero.Hp.Current <= 0
                    || !battle.ShouldContinueBattle
                    || battle.IsFleeing)
                {
                    return true;
                }

                if (BeltManager.Instance?.CurrentBelt?.View?.IsHidden == true)
                {
                    return true;
                }
            }

            if (phase == "ActiveDungeonBoard" || phase == "BoardTargeting" || phase == "BoardBeltConfirm")
            {
                var d = CurrentRun.Dungeon;
                if (d != null)
                {
                    if (d.Hero?.Hp == null || d.Hero.Hp.Current <= 0)
                    {
                        return true;
                    }
                    if (DungeonUtil.IsCurrentDungeonCompleted() && d.CurrentTutorial == null)
                    {
                        return true;
                    }
                    if (phase == "ActiveDungeonBoard" && (d.Board?.SelectedTile != null || d.Battle != null))
                    {
                        return true;
                    }
                    if (BeltManager.Instance?.CurrentBelt?.View?.IsHidden == true)
                    {
                        return true;
                    }
                }
            }

            if (top is DungeonCompletionView dcv)
            {
                if (dcv.OkCancelBar == null
                    || dcv.OkCancelBar.OkButton == null
                    || !dcv.OkCancelBar.OkButton.gameObject.activeInHierarchy
                    || dcv.OkCancelBar.gameObject.transform.localScale.x < 0.01f)
                {
                    return true;
                }
            }

            if (top is TreasureScene ts)
            {
                var mintBox = GetPrivateField<MintBoxView>(ts, "_mintBoxView")
                    ?? UnityEngine.Object.FindObjectOfType<MintBoxView>();
                bool animCompleted = GetPrivateField<bool>(ts, "_isAnimationCompleted");
                var bottomBar = GetPrivateField<OkCancelBottomBar>(ts, "_bottomBar");
                string animName = mintBox?.Animation?.AnimationState?.GetCurrent(0)?.Animation?.Name;
                if (mintBox == null || !mintBox.IsOpened || !animCompleted || bottomBar == null || animName == "closing")
                {
                    return true;
                }
            }

            if (top is ShopBox sb)
            {
                var bottomBar = GetPrivateField<CancelRerollDeckBar>(sb, "_bottomBar");
                if (sb.Bubbles == null
                    || sb.Items == null
                    || sb.Data?.Items == null
                    || bottomBar == null
                    || !bottomBar.gameObject.activeInHierarchy
                    || (sb.Box != null && DOTween.IsTweening(sb.Box.transform))
                    || DOTween.IsTweening(bottomBar.transform)
                    || DOTween.IsTweening(bottomBar.GetComponent<RectTransform>()))
                {
                    return true;
                }

                for (int i = 0; i < sb.Data.Items.Count; i++)
                {
                    if (sb.Data.Items[i] != null)
                    {
                        if (i >= sb.Items.Count || sb.Items[i] == null
                            || i >= sb.Bubbles.Count || sb.Bubbles[i] == null
                            || sb.Items[i].GetComponent<BuyItemBehavior>()?.Bubble == null)
                        {
                            return true;
                        }
                    }
                }
            }

            if (top is BuyItemView biv)
            {
                var item = GetPrivateField<BuyableItem>(biv, "_item");
                var itemView = GetPrivateField<GameObject>(biv, "_itemView");
                var okBar = GetPrivateField<OkCancelBottomBar>(biv, "_okBar");
                var selectItemScreen = GetPrivateField<SelectItemScreen>(biv, "_selectItemScreen");
                if (item == null
                    || itemView == null
                    || okBar == null
                    || !okBar.gameObject.activeInHierarchy
                    || selectItemScreen == null
                    || DOTween.IsTweening(itemView.transform)
                    || DOTween.IsTweening(okBar.GetComponent<RectTransform>()))
                {
                    return true;
                }
            }

            if (top is DeckBox db)
            {
                int expectedCards = db.Deck?.Cards?.Count(c => c != null && !c.Id.Equals("spacer")) ?? 0;
                if (db.TileViews == null || db.TileViews.Count < expectedCards)
                {
                    return true;
                }
            }

            if (top is DraftScreen draft)
            {
                var selectedTile = GetPrivateField<TileView>(draft, "_selectedTile");
                if (draft.DraftModel?.Tiles?.Count > 0 && selectedTile == null)
                {
                    return true;
                }
            }

            if (top is NewPrestigeLevelDialog npld)
            {
                if (npld.BottomBar == null || !npld.BottomBar.gameObject.activeInHierarchy)
                {
                    return true;
                }
            }

            if (top is BossIntroScene bis)
            {
                if (bis.Bar == null || bis.Bar.OkButton == null || !bis.Bar.OkButton.gameObject.activeInHierarchy)
                {
                    return true;
                }
            }

            if (top is SelectRewardOverviewDialog srod)
            {
                bool hasTreasure = srod.selectTreasureWidget != null
                    && srod.selectTreasureWidget.transform.parent != null
                    && srod.selectTreasureWidget.transform.parent.gameObject.activeInHierarchy;
                bool hasPerk = srod.selectPerkWidget != null
                    && srod.selectPerkWidget.transform.parent != null
                    && srod.selectPerkWidget.transform.parent.gameObject.activeInHierarchy;
                if (!hasTreasure && !hasPerk)
                {
                    return true;
                }
            }

            if (phase == "BetweenDungeonHub")
            {
                var ubb = ViewLocator.Instance?.UpgradeBottomBarView;
                if (ubb == null || !ubb.gameObject.activeInHierarchy)
                {
                    return true;
                }
            }

            if (phase == "RunOverDefeat" || phase == "RunOverVictory")
            {
                var ds = UnityEngine.Object.FindObjectOfType<DefeatScreen>();
                if (ds == null || ds.OkCancelBottomBar == null || !ds.OkCancelBottomBar.gameObject.activeInHierarchy)
                {
                    return true;
                }
            }

            if (phase == "JourneyMap")
            {
                var map = UnityEngine.Object.FindObjectOfType<NavigableMap>();
                if (map == null || map.OnContinueAction == null)
                {
                    return true;
                }
            }

            return false;
        }

        internal static bool CanAcquireBoardTile(AcquireTileBar bar)
        {
            if (bar == null || bar.SelectedTile == null) return false;
            if (bar.TakeButton == null || !bar.TakeButton.gameObject.activeInHierarchy || !bar.TakeButton.interactable)
            {
                return false;
            }
            var tile = bar.SelectedTile;
            if (!tile.IsAcquireable || !tile.CanAcquire) return false;
            if (CurrentRun.Dungeon == null || CurrentRun.Dungeon.Hero == null || CurrentRun.Dungeon.Belt == null) return false;

            int goldCost = GetSafeAdjustedGoldCost(tile);
            if (CurrentRun.Dungeon.Gold < goldCost) return false;

            bool wouldKill = CurrentRun.Dungeon.Hero.Hp.Current + BonusOnAcquire.HealthAmount(tile, out _) <= 0;
            if (wouldKill) return false;

            bool noRoom = CurrentRun.Dungeon.Belt.SafeNonNullTiles().Count(t => !t.IsReplaceable) == 4;
            if (noRoom && !tile.SkipInventory) return false;

            return true;
        }

        internal static int GetSafeAdjustedGoldCost(Tile tile)
        {
            if (tile == null) return 0;
            try
            {
                if (tile is BuyableItem buyable && CurrentRun.Dungeon != null && CurrentRun.Dungeon.Hero != null)
                {
                    return buyable.GetAdjustedGoldCost();
                }
            }
            catch { }

            if (tile is Item item) return item.Cost;
            if (tile is Ability ability) return ability.Cost;
            if (tile is Minion minion) return minion.Cost;
            return 0;
        }

        internal static string SafeGetName(Tile tile)
        {
            if (tile == null) return string.Empty;
            try
            {
                return tile.GetName() ?? tile.Name ?? tile.Id ?? string.Empty;
            }
            catch
            {
                return tile.Name ?? tile.Id ?? string.Empty;
            }
        }

        internal static string SafeGetDescription(Tile tile)
        {
            if (tile == null) return string.Empty;
            try
            {
                return tile.GetDescription() ?? tile.Description ?? string.Empty;
            }
            catch
            {
                return tile.Description ?? string.Empty;
            }
        }

        internal static int SafeGetDamageAmount(Item item)
        {
            if (item == null) return 0;
            try { return item.DamageAmount; }
            catch
            {
                int dmg = 0;
                foreach (var eff in item.EffectsReadOnly)
                {
                    dmg += eff.DamageAmount;
                }
                return dmg;
            }
        }

        internal static bool SafeCanActivateBeltTile(Hero hero, Tile tile, Belt belt)
        {
            if (hero == null || tile == null || belt == null || CurrentRun.Dungeon?.Board == null) return false;
            try { return BeltUtil.CanActivateTile(hero, tile, belt); }
            catch { return false; }
        }

        internal static int GetMintBoxSelectionCount()
        {
            int count = 3;
            if (CurrentRun.Meta?.Hero != null)
            {
                Prestige.EffectsForCurrentPrestigeLevel().ForEach(effect =>
                {
                    count = effect.ModifyTreasureChoiceCount(count);
                });
            }
            return count;
        }

        internal static int GetPerkSelectionCount()
        {
            int count = 4;
            if (CurrentRun.Meta?.Hero != null)
            {
                Prestige.EffectsForCurrentPrestigeLevel().ForEach(effect =>
                {
                    count = effect.ModifyPerkChoiceCount(count);
                });
            }
            return count;
        }

        public static string BuildStateJson()
        {
            string phase = GetUiPhase();
            bool isBusy = IsBusy(phase);
            int queuedEvents = Timeline.Instance.QueuedEventCount();

            var payload = new
            {
                ok = true,
                phase,
                isBusy,
                queuedEvents,
                meta = BuildMeta(),
                dungeon = BuildDungeon(),
                screenData = BuildScreenData(phase),
                legalActions = isBusy ? new List<object>() : GetLegalActions(phase)
            };

            return JsonConvert.SerializeObject(payload);
        }

        private static object BuildMeta()
        {
            var meta = CurrentRun.Meta;
            if (meta == null) return null;

            var currentDungeon = GetSafeCurrentDungeon();
            bool hasHero = meta.Hero != null;
            bool hasDeck = meta.HeroDeck?.Cards != null;

            int maxDeckSize = 0;
            int deckCount = 0;
            bool isDeckValid = false;
            if (hasHero && hasDeck)
            {
                try
                {
                    maxDeckSize = HeroUtil.MaxDeckSize(meta.Hero);
                    deckCount = HeroUtil.NumCardsInDeck(meta.HeroDeck);
                    isDeckValid = HeroUtil.IsDeckValid(meta.Hero, meta.HeroDeck);
                }
                catch { }
            }

            return new
            {
                heroClass = meta.Hero?.HeroClass.ToString(),
                heroName = meta.Hero?.Name,
                seed = meta.Seed,
                prestigeLevel = meta.PrestigeLevel,
                gems = meta.Gems,
                totalGemsEarned = meta.TotalGemsEarned,
                dungeonsCompleted = meta.DungeonsCompleted,
                currentDungeonIndex = meta.CurrentDungeonIndex,
                totalDungeons = meta.CurrentJourney?.Dungeons?.Count ?? 0,
                currentDungeonId = currentDungeon?.Id,
                currentDungeonName = currentDungeon?.Name,
                isVictory = meta.IsVictory,
                shopRerolls = meta.ShopRerolls,
                rerollCost = ShopUtil.RerollCost,
                maxDeckSize,
                deckCount,
                isDeckValid,
                perks = meta.Hero?.Perks?.Where(p => p != null).Select(p => new
                {
                    id = p.Id,
                    name = p.Name,
                    description = SafeGetPerkDescription(p)
                }).ToList(),
                heroDeck = meta.HeroDeck?.Cards?.Where(c => c != null).Select((c, idx) => new
                {
                    index = idx,
                    id = c.Id,
                    name = SafeGetName(c),
                    tileType = GetTileTypeName(c),
                    isCurse = c.IsCurse,
                    goldCost = GetSafeAdjustedGoldCost(c),
                    description = SafeGetDescription(c)
                }).ToList(),
                journey = meta.CurrentJourney?.Dungeons?.Select((d, idx) => d == null ? null : new
                {
                    index = idx,
                    id = d.Id,
                    name = d.Name,
                    tier = d.Tier,
                    isCompleted = d.IsCompleted
                }).ToList(),
                stats = new
                {
                    monstersDefeated = meta.MonstersDefeated,
                    tilesAcquired = meta.TilesAcquired,
                    damageDealt = meta.DamageDealt,
                    damageBlocked = meta.DamageBlocked,
                    goldEarned = meta.GoldEarned,
                    oneHitKos = meta.OneHitKos
                }
            };
        }

        private static string SafeGetPerkDescription(Trait perk)
        {
            if (perk == null) return string.Empty;
            try { return perk.GetDescription() ?? perk.Description ?? string.Empty; }
            catch { return perk.Description ?? string.Empty; }
        }

        private static object BuildDungeon()
        {
            var d = CurrentRun.Dungeon;
            if (d == null) return null;

            var belt = GetCurrentBelt();
            int boardCount = d.Board?.Tiles?.Count ?? 0;
            var boardList = new List<object>(9);
            for (int i = 0; i < 9; i++)
            {
                var tile = (i < boardCount) ? d.Board.Tiles[i] : null;
                boardList.Add(tile != null ? SerializeBoardTile(tile, i) : null);
            }

            int beltLen = belt?.Tiles?.Length ?? 0;
            var beltList = new List<object>(4);
            for (int i = 0; i < 4; i++)
            {
                var tile = (i < beltLen) ? belt.Tiles[i] : null;
                beltList.Add(tile != null ? SerializeBeltTile(tile, i, belt, d.Hero) : null);
            }

            Unit activeUnit = null;
            if (d.Hero != null && d.Belt?.Tiles != null)
            {
                try { activeUnit = ActiveHeroManager.Instance?.ActiveUnit; }
                catch { activeUnit = d.Hero; }
            }

            Tile nextCard = null;
            try
            {
                if (d.DungeonDeck?.Cards != null && d.DungeonDeck.Cards.Count > 0)
                {
                    nextCard = d.DungeonDeck.Cards[0];
                }
            }
            catch { }

            return new
            {
                gold = d.Gold,
                areInitialTasksCompleted = d.AreInitialTasksCompleted,
                dungeonDeckCount = d.DungeonDeck?.Cards?.Count ?? 0,
                nextTile = nextCard != null ? SerializeTileCore(nextCard) : null,
                queuedTilesCount = d.QueuedTilesToAdd?.Count ?? 0,
                hero = d.Hero == null ? null : SerializeHeroSummary(d, belt, activeUnit),
                board = boardList,
                belt = new
                {
                    isCompanionBelt = belt != null && belt != d.Belt,
                    slots = beltList
                },
                battle = d.Battle == null ? null : new
                {
                    monsterSlot = (d.Board != null && d.Battle.Monster != null) ? d.Board.IndexOfTile(d.Battle.Monster) : -1,
                    monsterId = d.Battle.Monster?.Id,
                    hasHeroAttackedAtLeastOnce = d.Battle.HasHeroAttackedAtLeastOnce,
                    shouldContinueBattle = d.Battle.ShouldContinueBattle,
                    isFleeing = d.Battle.IsFleeing,
                    monster = d.Battle.Monster != null ? SerializeMonsterSummary(d.Battle.Monster) : null
                }
            };
        }

        private static object SerializeHeroSummary(DungeonState d, Belt belt, Unit activeUnit)
        {
            var h = d.Hero;
            int maxHp = h.Hp?.Max ?? 0;
            try { if (d.Belt?.Tiles != null) maxHp = h.MaxHp; } catch { }

            int attack = h.Attack?.Current ?? 0;
            try
            {
                if (d.Hero?.Perks != null)
                {
                    attack = (h.Attack?.Current ?? 0) + Effect.TotalDamageAmount();
                }
                else if (CurrentRun.Meta?.Hero != null)
                {
                    attack = HeroUtil.GetBaseAttack(h);
                }
            }
            catch { }

            int block = 0;
            try { block = h.BlockAmount; } catch { }

            int thorns = 0;
            try { if (d.Belt?.Tiles != null) thorns = h.GetThornsAmount(); } catch { }

            int selfDmg = 0;
            try { if (d.Belt?.Tiles != null) selfDmg = h.SelfDamageAfterAttacking; } catch { }

            bool piercing = false;
            try { if (d.Belt?.Tiles != null) piercing = h.HasPiercingAttack(); } catch { }

            bool isQuick = false;
            try { if (belt?.Tiles != null) isQuick = HeroUtil.IsQuick(GlobalProvider.Provider); } catch { }

            return new
            {
                hp = h.Hp?.Current ?? 0,
                maxHp,
                baseMaxHp = h.Hp?.Max ?? 0,
                attack,
                block,
                thorns,
                selfDamageAfterAttacking = selfDmg,
                hasPiercingAttack = piercing,
                isQuick,
                buffs = SerializeBuffs(h.SafeBuffList),
                activeUnitType = activeUnit is Minion ? "minion" : "hero",
                activeUnitHp = activeUnit?.CurrentHp ?? (h.Hp?.Current ?? 0),
                activeUnitMaxHp = activeUnit?.MaxHp ?? maxHp,
                activeUnitBlock = activeUnit?.BlockAmount ?? block
            };
        }

        private static string GetTileTypeName(Tile tile)
        {
            if (tile is Monster) return "Monster";
            if (tile is Item) return "Item";
            if (tile is Ability) return "Ability";
            if (tile is Minion) return "Minion";
            return "Tile";
        }

        private static List<object> SerializeBuffs(List<Buff> buffs)
        {
            if (buffs == null) return new List<object>();
            return buffs.Where(b => b != null).Select(b => (object)new
            {
                id = b.Id,
                name = b.Name,
                level = b.Level,
                isBuff = b.IsBuff
            }).ToList();
        }

        private static object SerializeAttack(Attack atk)
        {
            if (atk == null) return null;
            return new
            {
                name = atk.Name,
                damage = atk.Damage,
                modifiedDamage = atk.ModifiedDamage,
                healing = atk.Healing,
                armor = atk.Armor,
                selfDamage = atk.SelfDamage,
                isPiercing = atk.IsPiercing,
                isQuick = atk.IsQuick,
                isNoop = atk.IsNoop,
                isPoisonous = atk.IsPoisonous,
                isWounding = atk.IsWounding,
                isDisarm = atk.IsDisarm,
                details = atk.Details?.Where(det => det != null).Select(det => new
                {
                    type = det.Type.ToString(),
                    value = det.GetValue != null ? det.GetValue() : det.Value,
                    description = det.Description
                }).ToList()
            };
        }

        private static object SerializeMonsterSummary(Monster m)
        {
            return new
            {
                id = m.Id,
                guid = m.Guid,
                name = SafeGetName(m),
                hp = m.Hp?.Current ?? 0,
                maxHp = m.Hp?.Max ?? 0,
                block = m.Block,
                armor = m.Armor,
                isBoss = m.IsBoss,
                isElite = m.IsElite,
                isStunned = m.IsStunned,
                isFrozen = m.IsFrozen,
                isPoisoned = m.IsPoisoned,
                isBurned = m.IsBurned,
                isCorrupted = m.IsCorrupted,
                isQuick = m.IsQuick,
                canBeTargeted = m.CanBeTargeted(),
                canAttack = m.CanAttack(),
                buffs = SerializeBuffs(m.SafeBuffList),
                currentAttack = SerializeAttack(m.CurrentAttack),
                specialDescription = m.SpecialDescription
            };
        }

        private static object SerializeTileCore(Tile tile)
        {
            var item = tile as Item;
            var ability = tile as Ability;
            var monster = tile as Monster;
            var minion = tile as Minion;

            return new
            {
                id = tile.Id,
                guid = tile.Guid,
                name = SafeGetName(tile),
                tileType = GetTileTypeName(tile),
                itemType = item != null ? item.ItemType.ToString() : null,
                isCurse = tile.IsCurse,
                isBlessing = tile.IsBlessing,
                isSelectable = tile.IsSelectable,
                isDefended = tile.View != null && tile.View.gameObject != null && tile.View.gameObject.GetComponent<Defended>() != null,
                isFinished = tile.IsFinished,
                isAcquireable = tile.IsAcquireable,
                isDiscardable = tile.IsDiscardable,
                isReplaceable = tile.IsReplaceable,
                skipInventory = tile.SkipInventory,
                requiresTarget = tile.RequiresTarget,
                goldCost = GetSafeAdjustedGoldCost(tile),
                blockAdded = tile.BlockAdded,
                damageAmount = SafeGetDamageAmount(item),
                durability = item?.Durability?.Current ?? ability?.Durability?.Current ?? 0,
                maxDurability = item?.Durability?.Max ?? ability?.Durability?.Max ?? 0,
                rechargeCount = tile.RechargeCount,
                canUseOutOfBattle = ability?.CanUseOutOfBattle ?? true,
                isPiercing = item?.IsPiercing ?? ability?.IsPiercing ?? false,
                description = SafeGetDescription(tile),
                monster = monster != null ? SerializeMonsterSummary(monster) : null,
                minion = minion != null ? new
                {
                    hp = minion.Hp?.Current ?? 0,
                    maxHp = minion.Hp?.Max ?? 0,
                    attack = minion.Attack,
                    armor = minion.Armor,
                    buffs = SerializeBuffs(minion.SafeBuffList)
                } : null
            };
        }

        private static object SerializeBoardTile(Tile tile, int slot)
        {
            return new
            {
                slot,
                tile = SerializeTileCore(tile)
            };
        }

        private static object SerializeBeltTile(Tile tile, int slot, Belt belt, Hero hero)
        {
            return new
            {
                slot,
                isSelected = belt.IsTileSelected(tile),
                canActivate = SafeCanActivateBeltTile(hero, tile, belt),
                hasConfirmButton = GetActiveConfirmButton(tile) != null,
                tile = SerializeTileCore(tile)
            };
        }

        private static object BuildScreenData(string phase)
        {
            var top = UiStackManager.Peek("main");
            var safeDungeon = GetSafeCurrentDungeon();

            switch (phase)
            {
                case "TutorialPrompt":
                {
                    var tut = UiStackManager.Peek("tutorial") as Tutorials.Tutorial;
                    return new
                    {
                        text = TutorialMessageView.Instance?.Body?.text ?? tut?.Text,
                        showNextButton = tut?.ShowNextButton ?? false
                    };
                }
                case "VictoryCutsceneDialog":
                {
                    var sd = UnityEngine.Object.FindObjectOfType<StandaloneDialog>();
                    return sd == null ? null : new
                    {
                        speaker = sd.SpeakerName?.text,
                        text = sd.DialogText?.text,
                        index = sd.CurrentContentIndex,
                        total = sd.Content?.Length ?? 0
                    };
                }
                case "ConfirmDialog":
                {
                    var ays = top as AreYouSureDialog;
                    return ays == null ? null : new
                    {
                        title = ays.Title?.text,
                        description = ays.Description?.text
                    };
                }
                case "NotesPopup":
                {
                    var kn = top as KrumitsNotes;
                    return kn == null ? null : new
                    {
                        tileId = kn.Tile?.Id,
                        tileName = kn.Tile?.Name,
                        description = kn.Description?.text
                    };
                }
                case "BoardTileAcquireOrDiscard":
                {
                    var bar = ViewLocator.Instance?.AcquireTileBar;
                    var tile = bar?.SelectedTile;
                    if (bar == null || tile == null || CurrentRun.Dungeon?.Hero == null) return null;
                    int healDelta = BonusOnAcquire.HealthAmount(tile, out _);
                    int goldDelta = BonusOnAcquire.GoldAmount(tile);
                    return new
                    {
                        tile = SerializeTileCore(tile),
                        goldCost = GetSafeAdjustedGoldCost(tile),
                        canAcquire = CanAcquireBoardTile(bar),
                        acquireProhibited = bar.ProhibitedIcon != null && bar.ProhibitedIcon.gameObject.activeSelf,
                        isDiscardable = tile.IsDiscardable,
                        discardHealthReward = safeDungeon != null ? HeroUtil.HealthFromDiscard(tile) : 0,
                        discardGoldReward = CurrentRun.Meta != null ? HeroUtil.GoldFromDiscard(tile) : 0,
                        acquireHealthDelta = healDelta,
                        acquireGoldDelta = goldDelta,
                        beltFull = CurrentRun.Dungeon.Belt != null && CurrentRun.Dungeon.Belt.SafeNonNullTiles().Count == 4
                    };
                }
                case "InspectTile":
                {
                    var sis = top as SelectItemScreen;
                    return sis?.Data == null ? null : new
                    {
                        tile = SerializeTileCore(sis.Data)
                    };
                }
                case "ReplaceBeltTile":
                {
                    var rts = top as ReplaceTileScreen;
                    var belt = CurrentRun.Dungeon?.Belt;
                    return rts == null ? null : new
                    {
                        acquiredTile = rts.AcquiredTile != null ? SerializeTileCore(rts.AcquiredTile) : null,
                        beltSlots = belt?.Tiles?.Select((t, i) => t == null ? null : new
                        {
                            slot = i,
                            isReplaceable = t.IsReplaceable,
                            tile = SerializeTileCore(t)
                        }).ToList()
                    };
                }
                case "BoardTargeting":
                {
                    var belt = GetCurrentBelt();
                    var sourceTile = belt?.SafeActiveTiles().FirstOrDefault(t => t != null && t.RequiresTarget);
                    int sourceSlot = (belt != null && sourceTile != null) ? belt.IndexOfTile(sourceTile) : -1;
                    var boardSlots = new List<int>();
                    var beltSlots = new List<int>();
                    if (belt != null && sourceTile != null)
                    {
                        foreach (var target in sourceTile.GetValidTargets().Distinct())
                        {
                            if (target?.View == null || target.View.gameObject.GetComponent<TileTargetBehavior>() == null) continue;
                            int bi = CurrentRun.Dungeon?.Board?.IndexOfTile(target) ?? -1;
                            if (bi >= 0) boardSlots.Add(bi);
                            int li = belt.IndexOfTile(target);
                            if (li >= 0) beltSlots.Add(li);
                        }
                    }
                    return new
                    {
                        sourceBeltSlot = sourceSlot,
                        sourceTileId = sourceTile?.Id,
                        sourceTileName = SafeGetName(sourceTile),
                        validBoardSlots = boardSlots,
                        validBeltSlots = beltSlots
                    };
                }
                case "BoardBeltConfirm":
                {
                    var belt = GetCurrentBelt();
                    var confirmSlots = new List<object>();
                    if (belt?.Tiles != null)
                    {
                        for (int i = 0; i < belt.Tiles.Length; i++)
                        {
                            var t = belt.Tiles[i];
                            if (t != null && belt.IsTileSelected(t) && GetActiveConfirmButton(t) != null)
                            {
                                confirmSlots.Add(new { slot = i, tileId = t.Id, tileName = SafeGetName(t) });
                            }
                        }
                    }
                    return new { confirmSlots };
                }
                case "PostDungeonRewardHub":
                {
                    var srod = top as SelectRewardOverviewDialog;
                    if (srod == null) return null;
                    var rewards = GetPrivateField<List<Reward>>(srod, "_rewards");
                    return new
                    {
                        treasureRemaining = rewards?.Count(r => r is LocationTreasure && !r.IsCompleted) ?? 0,
                        perkRemaining = rewards?.Count(r => r is Academy && !r.IsCompleted) ?? 0,
                        nextDungeonId = safeDungeon?.Id,
                        nextDungeonName = safeDungeon?.Name
                    };
                }
                case "MintBoxReward":
                {
                    var ts = top as TreasureScene;
                    if (ts == null) return null;
                    int numSelections = GetMintBoxSelectionCount();
                    return new
                    {
                        numSelections,
                        items = ts.Contents?.Where(t => t != null).Select((t, idx) => new
                        {
                            index = idx,
                            prohibited = idx >= numSelections,
                            tile = SerializeTileCore(t)
                        }).ToList()
                    };
                }
                case "CardDraft":
                {
                    var ds = top as DraftScreen;
                    if (ds == null) return null;
                    return new
                    {
                        tiles = ds.DraftModel?.Tiles?.Where(t => t != null).Select((t, idx) => new
                        {
                            index = idx,
                            tile = SerializeTileCore(t)
                        }).ToList()
                    };
                }
                case "PerkSelection":
                {
                    var tss = top as TraitSelectionScreen;
                    if (tss == null) return null;
                    int numSelections = GetPerkSelectionCount();
                    return new
                    {
                        numSelections,
                        perks = tss.Data?.Traits?.Where(p => p != null).Select((p, idx) => new
                        {
                            index = idx,
                            id = p.Id,
                            name = p.Name,
                            description = SafeGetPerkDescription(p),
                            prohibited = idx >= numSelections
                        }).ToList()
                    };
                }
                case "BetweenDungeonHub":
                {
                    bool hasHero = CurrentRun.Meta?.Hero != null;
                    bool hasDeck = CurrentRun.Meta?.HeroDeck?.Cards != null;
                    return new
                    {
                        nextDungeonId = safeDungeon?.Id,
                        nextDungeonName = safeDungeon?.Name,
                        gems = CurrentRun.Meta?.Gems ?? 0,
                        rerollCost = ShopUtil.RerollCost,
                        deckCount = hasDeck ? HeroUtil.NumCardsInDeck(CurrentRun.Meta.HeroDeck) : 0,
                        maxDeckSize = hasHero ? HeroUtil.MaxDeckSize(CurrentRun.Meta.Hero) : 0,
                        isDeckValid = hasHero && hasDeck && HeroUtil.IsDeckValid(CurrentRun.Meta.Hero, CurrentRun.Meta.HeroDeck)
                    };
                }
                case "Shop":
                {
                    var sb = top as ShopBox;
                    if (sb?.Data == null) return null;
                    int gems = CurrentRun.Meta?.Gems ?? 0;
                    return new
                    {
                        gems,
                        rerollCost = ShopUtil.RerollCost,
                        canReroll = gems >= ShopUtil.RerollCost,
                        items = sb.Data.Items?.Select((item, idx) =>
                        {
                            if (item == null) return null;
                            int cost = item.GetCost();
                            return (object)new
                            {
                                index = idx,
                                gemCost = cost,
                                affordable = gems >= cost,
                                tile = item is Tile t ? SerializeTileCore(t) : null,
                                name = item.GetName(),
                                description = item.GetDescription()
                            };
                        }).ToList()
                    };
                }
                case "ShopBuyConfirm":
                {
                    var biv = top as BuyItemView;
                    if (biv == null) return null;
                    var item = GetPrivateField<BuyableItem>(biv, "_item");
                    int idx = GetPrivateField<int>(biv, "_currentShopModelIndex");
                    int gems = CurrentRun.Meta?.Gems ?? 0;
                    int cost = item?.GetCost() ?? 0;
                    return new
                    {
                        index = idx,
                        gemCost = cost,
                        gems,
                        affordable = item != null && gems >= cost,
                        name = item?.GetName(),
                        description = item?.GetDescription(),
                        tile = item is Tile t ? SerializeTileCore(t) : null
                    };
                }
                case "DeckView":
                {
                    var db = top as DeckBox;
                    if (db == null) return null;
                    int gems = CurrentRun.Meta?.Gems ?? 0;
                    bool modifiable = CurrentRun.Meta != null
                        && (GlobalProvider.Provider.Meta?.CustomModifiers?.IsDeckModifiable ?? true);
                    return new
                    {
                        gems,
                        curseRemovalCost = ShopUtil.CurseRemovalCost,
                        baseGemsFromTrash = ShopUtil.BaseGemsFromTrash,
                        isDeckModifiable = modifiable,
                        cards = db.TileViews?.Select((tv, idx) =>
                        {
                            var tile = tv?.Data;
                            bool canTrash = modifiable && tile != null
                                && (!tile.IsCurse || gems >= ShopUtil.CurseRemovalCost);
                            int gemDelta = tile != null && tile.IsCurse
                                ? -ShopUtil.CurseRemovalCost
                                : ShopUtil.BaseGemsFromTrash;
                            return new
                            {
                                index = idx,
                                canTrash,
                                trashGemDelta = gemDelta,
                                tile = tile != null ? SerializeTileCore(tile) : null
                            };
                        }).ToList()
                    };
                }
                case "RunSummary":
                {
                    var ss = top as SummaryScreen;
                    if (ss?.RunDetail == null) return null;
                    return new
                    {
                        isVictory = ss.RunDetail.IsVictory,
                        score = ss.RunDetail.Score,
                        seed = ss.RunDetail.Seed,
                        heroClass = ss.RunDetail.HeroClass.ToString(),
                        difficulty = ss.RunDetail.Difficulty,
                        showRetry = ss.ShowRetry
                    };
                }
                case "JourneyMap":
                {
                    return new
                    {
                        currentDungeonIndex = CurrentRun.Meta?.CurrentDungeonIndex ?? 0,
                        currentDungeonId = safeDungeon?.Id,
                        currentDungeonName = safeDungeon?.Name
                    };
                }
                default:
                    return null;
            }
        }

        public static List<object> GetLegalActions(string phase)
        {
            var actions = new List<object>();
            var top = UiStackManager.Peek("main");

            switch (phase)
            {
                case "IntroAnimation":
                case "TutorialPrompt":
                case "VictoryCutsceneDialog":
                case "NotesPopup":
                case "BossIntro":
                case "PrestigeUnlocked":
                case "InspectTile":
                    actions.Add(new { type = "dismiss_modal" });
                    break;

                case "ConfirmDialog":
                    actions.Add(new { type = "confirm_dialog" });
                    actions.Add(new { type = "cancel_dialog" });
                    break;

                case "ActiveDungeonBoard":
                {
                    var d = CurrentRun.Dungeon;
                    if (d != null && d.Board?.Tiles != null)
                    {
                        if (!DungeonUtil.IsCurrentDungeonCompleted() || d.CurrentTutorial != null)
                        {
                            int boardCount = Math.Min(9, d.Board.Tiles.Count);
                            for (int i = 0; i < boardCount; i++)
                            {
                                var tile = d.Board.Tiles[i];
                                if (tile != null
                                    && !tile.IsFinished
                                    && tile.IsSelectable
                                    && (tile.View == null || tile.View.gameObject.GetComponent<Defended>() == null))
                                {
                                    actions.Add(new { type = "select_board", slot = i });
                                }
                            }
                        }
                        AddBeltToggleActions(actions, GetCurrentBelt(), d.Hero);
                    }
                    break;
                }

                case "BoardTileAcquireOrDiscard":
                {
                    var bar = ViewLocator.Instance?.AcquireTileBar;
                    if (bar != null)
                    {
                        if (CanAcquireBoardTile(bar))
                        {
                            actions.Add(new { type = "acquire_tile" });
                        }
                        if (bar.SelectedTile != null && bar.SelectedTile.IsDiscardable
                            && bar.TrashButton != null && bar.TrashButton.gameObject.activeInHierarchy && bar.TrashButton.interactable)
                        {
                            actions.Add(new { type = "discard_tile" });
                        }
                        actions.Add(new { type = "cancel_tile" });
                    }
                    break;
                }

                case "ReplaceBeltTile":
                {
                    var rts = top as ReplaceTileScreen;
                    var belt = CurrentRun.Dungeon?.Belt;
                    if (belt?.Tiles != null)
                    {
                        for (int i = 0; i < belt.Tiles.Length; i++)
                        {
                            if (belt.Tiles[i] != null && belt.Tiles[i].IsReplaceable)
                            {
                                actions.Add(new { type = "replace_belt", slot = i });
                            }
                        }
                    }
                    if (rts == null || rts.AcquiredTile == null || rts.AcquiredTile.IsReplaceable)
                    {
                        actions.Add(new { type = "cancel_replace" });
                    }
                    break;
                }

                case "BoardTargeting":
                {
                    var belt = GetCurrentBelt();
                    var sourceTile = belt?.SafeActiveTiles().FirstOrDefault(t => t != null && t.RequiresTarget);
                    if (belt != null && sourceTile != null)
                    {
                        int sourceSlot = belt.IndexOfTile(sourceTile);
                        var seenBoard = new HashSet<int>();
                        var seenBelt = new HashSet<int>();
                        foreach (var target in sourceTile.GetValidTargets())
                        {
                            if (target?.View == null || target.View.gameObject.GetComponent<TileTargetBehavior>() == null) continue;
                            int bi = CurrentRun.Dungeon?.Board?.IndexOfTile(target) ?? -1;
                            if (bi >= 0 && seenBoard.Add(bi))
                            {
                                actions.Add(new { type = "target_board", slot = bi });
                            }
                            int li = belt.IndexOfTile(target);
                            if (li >= 0 && seenBelt.Add(li))
                            {
                                actions.Add(new { type = "target_belt", slot = li });
                            }
                        }
                        if (sourceSlot >= 0)
                        {
                            actions.Add(new { type = "cancel_target", slot = sourceSlot });
                        }
                    }
                    break;
                }

                case "BoardBeltConfirm":
                {
                    var belt = GetCurrentBelt();
                    if (belt?.Tiles != null)
                    {
                        for (int i = 0; i < belt.Tiles.Length; i++)
                        {
                            var t = belt.Tiles[i];
                            if (t != null && belt.IsTileSelected(t) && GetActiveConfirmButton(t) != null)
                            {
                                if (CanConfirmBeltTile(t))
                                {
                                    actions.Add(new { type = "confirm_belt", slot = i });
                                }
                                actions.Add(new { type = "cancel_belt_confirm", slot = i });
                            }
                        }
                    }
                    break;
                }

                case "ActiveBattle":
                {
                    var d = CurrentRun.Dungeon;
                    if (d?.Battle != null)
                    {
                        actions.Add(new { type = "attack" });
                        if (!d.Battle.HasHeroAttackedAtLeastOnce)
                        {
                            actions.Add(new { type = "cancel_battle" });
                        }
                        else
                        {
                            actions.Add(new { type = "flee_battle" });
                        }
                        var belt = GetCurrentBelt();
                        AddBeltToggleActions(actions, belt, d.Hero);
                        if (belt?.Tiles != null)
                        {
                            for (int i = 0; i < belt.Tiles.Length; i++)
                            {
                                var t = belt.Tiles[i];
                                if (t != null && belt.IsTileSelected(t) && GetActiveConfirmButton(t) != null && CanConfirmBeltTile(t))
                                {
                                    actions.Add(new { type = "confirm_belt", slot = i });
                                }
                            }
                        }
                    }
                    break;
                }

                case "DungeonCompleteBanner":
                    actions.Add(new { type = "confirm_dungeon_complete" });
                    break;

                case "PostDungeonRewardHub":
                {
                    if (top is SelectRewardOverviewDialog srod)
                    {
                        if (srod.selectTreasureWidget != null
                            && srod.selectTreasureWidget.transform.parent != null
                            && srod.selectTreasureWidget.transform.parent.gameObject.activeInHierarchy)
                        {
                            actions.Add(new { type = "open_treasure" });
                        }
                        if (srod.selectPerkWidget != null
                            && srod.selectPerkWidget.transform.parent != null
                            && srod.selectPerkWidget.transform.parent.gameObject.activeInHierarchy)
                        {
                            actions.Add(new { type = "open_perk" });
                        }
                    }
                    break;
                }

                case "MintBoxReward":
                {
                    if (top is TreasureScene ts && ts.Contents != null)
                    {
                        int maxValid = Math.Min(ts.Contents.Count, GetMintBoxSelectionCount());
                        for (int i = 0; i < maxValid; i++)
                        {
                            actions.Add(new { type = "pick_treasure", index = i });
                        }
                        actions.Add(new { type = "skip_treasure" });
                    }
                    break;
                }

                case "CardDraft":
                {
                    if (top is DraftScreen ds && ds.DraftModel?.Tiles != null)
                    {
                        for (int i = 0; i < ds.DraftModel.Tiles.Count; i++)
                        {
                            actions.Add(new { type = "pick_draft", index = i });
                        }
                        actions.Add(new { type = "skip_draft" });
                    }
                    break;
                }

                case "PerkSelection":
                {
                    if (top is TraitSelectionScreen tss && tss.Data?.Traits != null)
                    {
                        int maxValid = Math.Min(tss.Data.Traits.Count, GetPerkSelectionCount());
                        for (int i = 0; i < maxValid; i++)
                        {
                            actions.Add(new { type = "pick_perk", index = i });
                        }
                        actions.Add(new { type = "skip_perk" });
                    }
                    break;
                }

                case "BetweenDungeonHub":
                {
                    if (CurrentRun.Meta?.Hero != null && CurrentRun.Meta.HeroDeck?.Cards != null
                        && HeroUtil.IsDeckValid(CurrentRun.Meta.Hero, CurrentRun.Meta.HeroDeck))
                    {
                        actions.Add(new { type = "continue_journey" });
                    }
                    var ubb = ViewLocator.Instance?.UpgradeBottomBarView;
                    if (ubb == null || ubb.ShopButton == null || ubb.ShopButton.gameObject.activeInHierarchy)
                    {
                        actions.Add(new { type = "open_shop" });
                    }
                    if (ubb == null || ubb.DeckButton == null || ubb.DeckButton.gameObject.activeInHierarchy)
                    {
                        actions.Add(new { type = "open_deck" });
                    }
                    break;
                }

                case "Shop":
                {
                    if (top is ShopBox sb && sb.Data?.Items != null)
                    {
                        int gems = CurrentRun.Meta?.Gems ?? 0;
                        for (int i = 0; i < sb.Data.Items.Count; i++)
                        {
                            var item = sb.Data.Items[i];
                            if (item != null && gems >= item.GetCost())
                            {
                                actions.Add(new { type = "shop_buy", index = i });
                            }
                        }
                        if (gems >= ShopUtil.RerollCost)
                        {
                            actions.Add(new { type = "shop_reroll" });
                        }
                        actions.Add(new { type = "close_shop" });
                    }
                    break;
                }

                case "ShopBuyConfirm":
                {
                    if (top is BuyItemView biv)
                    {
                        var item = GetPrivateField<BuyableItem>(biv, "_item");
                        if (item != null && (CurrentRun.Meta?.Gems ?? 0) >= item.GetCost())
                        {
                            actions.Add(new { type = "confirm_shop_buy" });
                        }
                        actions.Add(new { type = "cancel_shop_buy" });
                    }
                    break;
                }

                case "DeckView":
                {
                    if (top is DeckBox db)
                    {
                        int gems = CurrentRun.Meta?.Gems ?? 0;
                        bool modifiable = CurrentRun.Meta != null
                            && (GlobalProvider.Provider.Meta?.CustomModifiers?.IsDeckModifiable ?? true);
                        if (modifiable && db.TileViews != null)
                        {
                            for (int i = 0; i < db.TileViews.Count; i++)
                            {
                                var tile = db.TileViews[i]?.Data;
                                if (tile != null && (!tile.IsCurse || gems >= ShopUtil.CurseRemovalCost))
                                {
                                    actions.Add(new { type = "deck_trash", index = i });
                                }
                            }
                        }
                        actions.Add(new { type = "close_deck" });
                    }
                    break;
                }

                case "JourneyMap":
                    actions.Add(new { type = "enter_dungeon" });
                    break;

                case "RunOverDefeat":
                case "RunOverVictory":
                    actions.Add(new { type = "continue_run_over" });
                    break;

                case "RunSummary":
                {
                    if (top is SummaryScreen ss)
                    {
                        if (ss.ShowRetry && ss._BottomBar != null && ss._BottomBar.OkButton != null && ss._BottomBar.OkButton.gameObject.activeInHierarchy)
                        {
                            actions.Add(new { type = "retry_run" });
                        }
                        actions.Add(new { type = "return_to_menu" });
                    }
                    break;
                }
            }

            return actions;
        }

        private static void AddBeltToggleActions(List<object> actions, Belt belt, Hero hero)
        {
            if (belt?.Tiles == null || hero == null) return;
            for (int i = 0; i < belt.Tiles.Length; i++)
            {
                var tile = belt.Tiles[i];
                if (tile != null && (belt.IsTileSelected(tile) || SafeCanActivateBeltTile(hero, tile, belt)))
                {
                    actions.Add(new { type = "toggle_belt", slot = i });
                }
            }
        }
    }
}
