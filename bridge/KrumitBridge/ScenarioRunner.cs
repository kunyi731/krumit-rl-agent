using System;
using System.Collections.Generic;
using System.Linq;
using Code.dungeon;
using Code.dungeon.achievements;
using Code.dungeon.attacks.buffs;
using Code.dungeon.effects;
using DG.Tweening;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using UnityEngine;

namespace KrumitBridge
{
    public static class ScenarioRunner
    {
        private static string Err(string message)
        {
            return JsonConvert.SerializeObject(new { ok = false, error = message });
        }

        private static List<string> ParseStringList(JObject req, string key, int? maxCount, List<string> defaultList)
        {
            if (!req.TryGetValue(key, out var tok) || tok.Type == JTokenType.Null)
            {
                return defaultList;
            }
            if (!(tok is JArray arr))
            {
                throw new ArgumentException($"'{key}' must be an array");
            }
            var list = new List<string>();
            int limit = maxCount.HasValue ? Math.Min(maxCount.Value, arr.Count) : arr.Count;
            for (int i = 0; i < limit; i++)
            {
                var item = arr[i];
                list.Add(item == null || item.Type == JTokenType.Null ? null : item.Value<string>());
            }
            if (maxCount.HasValue)
            {
                while (list.Count < maxCount.Value)
                {
                    list.Add(null);
                }
            }
            return list;
        }

        public static string RunScenario(string body)
        {
            if (Singleton<Storage>.Instance?.ActiveSave == null)
            {
                return Err("ActiveSave not loaded yet (wait for GameScene)");
            }

            JObject req;
            try
            {
                req = string.IsNullOrWhiteSpace(body) ? new JObject() : JObject.Parse(body);
            }
            catch (Exception ex)
            {
                return Err($"Invalid JSON: {ex.Message}");
            }

            int seed = (req.TryGetValue("seed", out var seedTok) && seedTok.Type != JTokenType.Null)
                ? seedTok.Value<int>()
                : 42;

            int prestige = (req.TryGetValue("prestige", out var prestigeTok) && prestigeTok.Type != JTokenType.Null)
                ? Mathf.Clamp(prestigeTok.Value<int>(), 0, Prestige.CurrentMaxLevel)
                : 0;

            string heroStr = req.Value<string>("hero") ?? "warrior";
            if (!Enum.TryParse<HeroClass>(heroStr, true, out var heroClass)
                || heroClass == HeroClass.unknown
                || heroClass == HeroClass.neutral)
            {
                return Err($"Invalid hero class: '{heroStr}'");
            }

            int? heroLevel = (req.TryGetValue("heroLevel", out var lvlTok) && lvlTok.Type != JTokenType.Null)
                ? Mathf.Clamp(lvlTok.Value<int>(), 0, HeroUtil.MAX_HERO_LEVEL)
                : (int?)null;

            string dungeonId = req.Value<string>("dungeonId") ?? "DustyBasement";
            var subDungeonCheck = Dungeons.SubDungeonById(dungeonId);
            if (subDungeonCheck == null)
            {
                return Err($"Unknown dungeonId: '{dungeonId}'");
            }

            int heroMaxHp = (req.TryGetValue("heroMaxHp", out var maxHpTok) && maxHpTok.Type != JTokenType.Null)
                ? Math.Max(1, maxHpTok.Value<int>())
                : 10;
            int heroHp = (req.TryGetValue("heroHp", out var hpTok) && hpTok.Type != JTokenType.Null)
                ? Mathf.Clamp(hpTok.Value<int>(), 1, heroMaxHp)
                : heroMaxHp;
            int heroBaseAttack = (req.TryGetValue("heroBaseAttack", out var atkTok) && atkTok.Type != JTokenType.Null)
                ? Math.Max(0, atkTok.Value<int>())
                : 2;
            int gold = (req.TryGetValue("gold", out var goldTok) && goldTok.Type != JTokenType.Null)
                ? Math.Max(0, goldTok.Value<int>())
                : 10;

            bool triggerDungeonStart = req.TryGetValue("triggerDungeonStart", out var tdsTok)
                && tdsTok.Type == JTokenType.Boolean
                && tdsTok.Value<bool>();

            List<string> perks;
            List<string> board;
            List<string> belt;
            List<string> deck;
            try
            {
                perks = ParseStringList(req, "perks", null, new List<string> { "Sturdy" })
                    .Where(p => !string.IsNullOrEmpty(p))
                    .ToList();
                board = ParseStringList(req, "board", 9, Enumerable.Repeat<string>(null, 9).ToList());
                belt = ParseStringList(req, "belt", 4, Enumerable.Repeat<string>(null, 4).ToList());
                deck = ParseStringList(req, "deck", null, new List<string>())
                    .Where(d => !string.IsNullOrEmpty(d))
                    .ToList();
            }
            catch (Exception ex)
            {
                return Err(ex.Message);
            }

            // Validate all IDs upfront before wiping current state
            foreach (string perkId in perks)
            {
                if (TileFactory.PerkById(perkId) == null)
                {
                    return Err($"Unknown perkId: '{perkId}'");
                }
            }
            foreach (string tileId in board.Concat(belt).Concat(deck))
            {
                if (tileId == null) continue;
                if (TileFactory.TileById(tileId, GlobalProvider.Provider) == null)
                {
                    return Err($"Unknown tileId: '{tileId}'");
                }
            }

            ActionDispatcher.ResetGameForNewRun();

            if (heroLevel.HasValue)
            {
                ActionDispatcher.SetHeroLevel(heroClass, heroLevel.Value);
            }

            Timeline.Instance.QueueAction(new CreateNewRunTask());
            Timeline.Instance.QueueAction(new ActionTask(() =>
            {
                CurrentRun.Meta.Seed = seed;
                CurrentRun.Meta.Rng = new System.Random(seed);
                CurrentRun.Meta.GameMode = new GameModeNukropolis();
                CurrentRun.Meta.PrestigeLevel = prestige;
                var journey = new Journey { Id = "Nukropolis" };
                journey.Dungeons.Add(Dungeons.SubDungeonById(dungeonId));
                CurrentRun.Meta.CurrentJourney = journey;
            }));
            Timeline.Instance.QueueAction(new BeginDungeonRunTask(heroClass));
            Timeline.Instance.QueueAction(new ActionTask(() =>
            {
                SetupScenarioDungeon(heroClass, heroHp, heroMaxHp, heroBaseAttack, gold, perks, deck);
            }));
            Timeline.Instance.QueueAction(new KrumitShowBoardTask());
            Timeline.Instance.QueueAction(new ActionTask(() =>
            {
                PopulateScenarioTiles(board, belt, triggerDungeonStart);
            }));

            return JsonConvert.SerializeObject(new
            {
                ok = true,
                scenario = new
                {
                    seed,
                    hero = heroClass.ToString(),
                    prestige,
                    heroLevel = HeroUtil.GetLevelForHero(heroClass),
                    dungeonId,
                    heroHp,
                    heroMaxHp,
                    heroBaseAttack,
                    gold,
                    perks,
                    board,
                    belt,
                    deck,
                    triggerDungeonStart
                }
            });
        }

        private static void SetupScenarioDungeon(
            HeroClass heroClass,
            int heroHp,
            int heroMaxHp,
            int heroBaseAttack,
            int gold,
            List<string> perks,
            List<string> deck)
        {
            AutosaveManager.Stop();
            Singleton<MusicManager>.Instance.StopIntroMusic();
            Singleton<MusicManager>.Instance.StopShopMusic();
            Singleton<MusicManager>.Instance.StartDungeonMusic(1f);
            SettingsBar.Hide();

            CurrentRun.BeginNewDungeon();
            var d = CurrentRun.Dungeon;
            d.AreInitialTasksCompleted = false;

            d.Hero = HeroFactory.CreateHero(heroClass);
            d.Hero.Perks.Clear();
            CurrentRun.Meta.Hero.Perks.Clear();
            foreach (string perkId in perks)
            {
                var metaPerk = TileFactory.PerkById(perkId);
                var dungeonPerk = TileFactory.PerkById(perkId);
                if (metaPerk != null) CurrentRun.Meta.Hero.Perks.Add(metaPerk);
                if (dungeonPerk != null) d.Hero.Perks.Add(dungeonPerk);
            }

            d.Hero.Hp.UpdateMax(heroMaxHp);
            d.Hero.Hp.Set(heroHp);
            CurrentRun.Meta.Hero.Hp.UpdateMax(heroMaxHp);
            CurrentRun.Meta.Hero.Hp.Set(heroHp);

            d.Hero.Attack.UpdateMax(heroBaseAttack);
            d.Hero.Attack.Set(heroBaseAttack);
            CurrentRun.Meta.Hero.Attack.UpdateMax(heroBaseAttack);
            CurrentRun.Meta.Hero.Attack.Set(heroBaseAttack);

            d.Gold = gold;

            for (int i = 0; i <= CurrentRun.Meta.PrestigeLevel; i++)
            {
                var level = Prestige.GetLevel(d.Hero.HeroClass, i);
                if (level.EffectGenerator != null)
                {
                    d.GlobalEffects.Add(level.EffectGenerator());
                }
            }

            d.GlobalEffects.Add(new FireAmbience());
            d.GlobalEffects.Add(new DuckAmbiences());
            d.GlobalEffects.Add(new MusicManager.StopBossMusicOnDeath());
            d.GlobalEffects.Add(new EncyclopediaListener());
            d.GlobalEffects.Add(new GlobalStatListener());
            d.GlobalEffects.Add(new AchievementBossKill());
            d.GlobalEffects.Add(new AchievementParry());
            d.GlobalEffects.Add(new AchievementKnifeThroughButter());
            d.GlobalEffects.Add(new AchievementGoodMedicine());
            d.GlobalEffects.Add(new AchievementPoisonEnemy());
            d.GlobalEffects.Add(new AchievementLootHoarder());
            d.GlobalEffects.Add(new DualGreatAxe());
            d.GlobalEffects.Add(new WhatsYoursIsMine());
            d.GlobalEffects.Add(new SleepMyChild());
            d.GlobalEffects.Add(new Shocking());
            d.GlobalEffects.Add(new TheOldSwitcheroo());
            d.GlobalEffects.Add(new EveryDayImHustling());
            d.GlobalEffects.Add(new LadyLancelot());
            d.GlobalEffects.Add(new TrapperAchievement());
            d.GlobalEffects.Add(new TheMightyOrhu());
            d.GlobalEffects.Add(new LoyalCompanion());
            KrumitSoundBoard.AddSoundEvents(d);

            ViewLocator.Instance.BoardView.Attach(d.Board);
            ViewLocator.Instance.BoardView.Recycle();

            d.Board.Tiles.Clear();
            for (int i = 0; i < Numbers.Board.BOARD_TILE_COUNT; i++)
            {
                d.Board.Tiles.Add(null);
            }

            d.DungeonDeck = new Deck<Tile>();
            foreach (string cardId in deck)
            {
                var card = TileFactory.TileById(cardId, GlobalProvider.Provider);
                if (card != null)
                {
                    d.DungeonDeck.AddCard(card);
                }
            }
            d.QueuedTilesToAdd.Clear();

            DungeonUtil.DoCommonDungeonSetup();
            AutosaveManager.Stop();
            Singleton<MusicManager>.Instance.DungeonMusicController.NextTrack();
        }

        private static void PopulateScenarioTiles(List<string> board, List<string> belt, bool triggerDungeonStart)
        {
            var d = CurrentRun.Dungeon;
            if (d == null) return;

            for (int i = 0; i < 4; i++)
            {
                string beltId = i < belt.Count ? belt[i] : null;
                if (string.IsNullOrEmpty(beltId)) continue;

                var tile = TileFactory.TileById(beltId, GlobalProvider.Provider);
                if (tile == null) continue;

                d.Belt.Tiles[i] = tile;
                var tv = tile.CreateViewPrefab();
                tv.Attach(tile);
                tv.gameObject.transform.SetParent(ViewLocator.Instance.BeltView.BeltSlots[i].transform);
                tv.gameObject.transform.localPosition = Vector3.zero;
                tv.gameObject.transform.localScale = Vector3.one;
                tv.gameObject.AddComponent<ShowInfoInBeltBehavior>();
                tv.gameObject.AddComponent<BeltItemTapListener>();
                if (tile is Item) tv.gameObject.AddComponent<ItemLevelRenderer>();
                var par = tv.gameObject.AddComponent<PrimaryAttributeRenderer>();
                par.Sync();

                tile.OnAcquired();
                Singleton<ProcessorPipeline>.Instance.OnTileAcquired(tile);
            }

            for (int i = 0; i < 9; i++)
            {
                string boardId = i < board.Count ? board[i] : null;
                if (string.IsNullOrEmpty(boardId)) continue;

                var tile = TileFactory.TileById(boardId, GlobalProvider.Provider);
                if (tile == null) continue;

                SpawnTileOnBoardTask.ExecuteLogic(d.Board, i, tile, respectGravity: false);

                var floorSlot = ViewLocator.Instance.BoardView.FloorTiles[i];
                var tv = tile.View;
                tv.gameObject.transform.SetParent(floorSlot.transform);
                tv.gameObject.transform.localPosition = Vector3.zero;
                tv.gameObject.transform.localScale = new Vector3(
                    Numbers.Board.TILE_BOARD_SCALE,
                    Numbers.Board.TILE_BOARD_SCALE,
                    1f);
                tv.gameObject.transform.rotation = Quaternion.identity;

                if (!tile.IsAcquireOnSpawn)
                {
                    var selectBehavior = tv.gameObject.AddComponent<SelectTileOnBoardBehavior>();
                    selectBehavior.IsClickEnabled = true;
                    tv.gameObject.AddComponent<ShowActionButtonsBehavior>();
                }
                if (tile is Ability)
                {
                    tv.gameObject.AddComponent<AbilityBoardRenderer>()?.Sync();
                }
                if (tile is Item)
                {
                    tv.gameObject.AddComponent<ItemLevelRenderer>();
                }

                if (tile is Monster m && m.IsBoss)
                {
                    m.IsIntroduced = true;
                }
                tile.OnCreate();
                Effect.NotifyOnAddedToDungeon(tile);
            }

            // Sync Defender / DefendedEffect across all board rows after all tiles are placed
            foreach (var tile in d.Board.SafeNonNullTiles())
            {
                if (tile is Monster m)
                {
                    foreach (var s in m.SafeSpecials) s.OnGravityFinished();
                }
                foreach (var eff in tile.EffectsReadOnly.ToList())
                {
                    eff.OnPreGravity();
                    eff.OnGravityFinished();
                }
            }
            Singleton<ProcessorPipeline>.Instance.OnPostGravity();

            if (triggerDungeonStart)
            {
                Singleton<ProcessorPipeline>.Instance.OnDungeonStart();
                Effect.NotifyOnDungeonStarted();
            }

            ViewLocator.Instance.BeltView.Show();
            DOTween.Kill(ViewLocator.Instance.BeltView.gameObject.transform, true);
            ViewLocator.Instance.BeltView.IsHidden = false;

            TopBar.Create()?.Show();
            TopBar.Instance?.Sync();
            ViewLocator.Instance.BoardView.CoinAmount?.Sync();
            ViewLocator.Instance.BoardView.Sync();
            d.Belt.SyncTiles();
            d.Hero.View?.Sync();
            TimerObject.Instance?.Start();
            d.AreInitialTasksCompleted = true;
        }
    }
}
