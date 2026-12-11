using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using Newtonsoft.Json;
using UnityEngine.SceneManagement;

namespace KrumitBridge
{
    public static class CatalogDumper
    {
        private static readonly BindingFlags AnyFlags =
            BindingFlags.Instance | BindingFlags.Static | BindingFlags.NonPublic | BindingFlags.Public;

        public static string DumpCatalogJson()
        {
            var scene = SceneManager.GetActiveScene();
            if (scene.name == "LoadScene" || Singleton<Storage>.Instance?.ActiveSave == null)
            {
                return JsonConvert.SerializeObject(new
                {
                    ok = false,
                    error = "Game catalog not loaded yet (wait for GameScene)"
                });
            }

            var errors = new List<string>();
            var poolMap = ReadCardPoolMap(errors);
            if (poolMap.Count == 0)
            {
                return JsonConvert.SerializeObject(new
                {
                    ok = false,
                    error = "CardPools not loaded yet (wait for GameScene)"
                });
            }

            var heroes = DumpHeroes(errors);
            var cards = new List<object>();
            var monsters = new List<object>();
            DumpTiles(poolMap, cards, monsters, errors);

            var perks = DumpPerks(errors);
            var dungeons = DumpDungeons(errors);
            var attackModifierDeck = DumpAttackModifierDeck(errors);
            var constants = DumpConstants(errors);

            return JsonConvert.SerializeObject(new
            {
                ok = true,
                heroes,
                cardPools = poolMap.ToDictionary(
                    kv => kv.Key,
                    kv => new
                    {
                        tileId = kv.Value.TileId,
                        heroClass = kv.Value.HeroClass.ToString(),
                        unlockLevel = kv.Value.UnlockLevel,
                        rarity = kv.Value.Rarity
                    }),
                cards,
                monsters,
                perks,
                dungeons,
                attackModifierDeck,
                constants,
                errors
            });
        }

        private static Dictionary<string, CardPools.CardPoolEntry> ReadCardPoolMap(List<string> errors)
        {
            var result = new Dictionary<string, CardPools.CardPoolEntry>();
            try
            {
                var inst = Singleton<CardPools>.Instance;
                if (inst == null) return result;
                var field = typeof(CardPools).GetField("_tileIdToCardPoolMap", AnyFlags);
                if (field?.GetValue(inst) is Dictionary<string, CardPools.CardPoolEntry> map)
                {
                    foreach (var kv in map)
                    {
                        result[kv.Key] = kv.Value;
                    }
                }
            }
            catch (Exception ex)
            {
                errors.Add($"CardPools._tileIdToCardPoolMap: {ex.Message}");
            }
            return result;
        }

        private static Dictionary<string, int> StartingDeckForHero(HeroClass heroClass)
        {
            return heroClass switch
            {
                HeroClass.mage => new Dictionary<string, int>
                {
                    ["Icebolt"] = 2,
                    ["Fireball"] = 2,
                    ["MageRobes"] = 2,
                    ["Scorch"] = 2,
                    ["MinorHealth"] = 1,
                    ["TreasureChest"] = 1
                },
                HeroClass.priest => new Dictionary<string, int>
                {
                    ["HolyHammer"] = 2,
                    ["FlashHeal"] = 2,
                    ["UnsavoryRelic"] = 2,
                    ["Renounce"] = 2,
                    ["TreasureChest"] = 1,
                    ["MinorHealth"] = 1
                },
                HeroClass.rogue => new Dictionary<string, int>
                {
                    ["Stab"] = 2,
                    ["Knockout"] = 1,
                    ["Dagger"] = 2,
                    ["Hide"] = 1,
                    ["LeatherHelm"] = 2,
                    ["MinorHealth"] = 1,
                    ["TreasureChest"] = 1
                },
                HeroClass.necromancer => new Dictionary<string, int>
                {
                    ["Scythe"] = 2,
                    ["LifeSip"] = 2,
                    ["HeartyBones"] = 2,
                    ["AcolyteRobes"] = 2,
                    ["MinorHealth"] = 1,
                    ["TreasureChest"] = 1
                },
                HeroClass.hunter => new Dictionary<string, int>
                {
                    ["HuntersRifle"] = 2,
                    ["TakeAim"] = 2,
                    ["SoothePet"] = 2,
                    ["QuickShot"] = 2,
                    ["MinorHealth"] = 1,
                    ["TreasureChest"] = 1
                },
                _ => new Dictionary<string, int>
                {
                    ["ChainMail"] = 2,
                    ["Slash"] = 2,
                    ["BucketHelm"] = 1,
                    ["ShortSword"] = 3,
                    ["MinorHealth"] = 1,
                    ["TreasureChest"] = 1
                }
            };
        }

        private static List<object> DumpHeroes(List<string> errors)
        {
            var list = new List<object>();
            foreach (var hc in HeroFactory.AllHeroes)
            {
                try
                {
                    var hero = HeroFactory.CreateHero(hc);
                    list.Add(new
                    {
                        heroClass = hero.HeroClass.ToString(),
                        name = hero.Name,
                        baseHp = hero.Hp?.Max ?? Numbers.Hero.BASE_HP,
                        baseAttack = hero.Attack?.Max ?? Numbers.Hero.BASE_ATTACK,
                        startingPerks = hero.Perks?.Select(p => p.Id).ToList() ?? new List<string>(),
                        startingDeck = StartingDeckForHero(hc)
                    });
                }
                catch (Exception ex)
                {
                    errors.Add($"Hero {hc}: {ex.Message}");
                }
            }
            return list;
        }

        private static void DumpTiles(
            Dictionary<string, CardPools.CardPoolEntry> poolMap,
            List<object> cards,
            List<object> monsters,
            List<string> errors)
        {
            var methods = typeof(TileFactory).GetMethods(BindingFlags.Public | BindingFlags.Static);
            foreach (var m in methods)
            {
                if (m.ReturnType != typeof(Tile) || m.GetParameters().Length != 0) continue;

                try
                {
                    var tile = TileFactory.TileById(m.Name, GlobalProvider.Provider);
                    if (tile == null)
                    {
                        errors.Add($"Tile {m.Name}: returned null");
                        continue;
                    }

                    if (tile is Monster monster)
                    {
                        monsters.Add(SerializeCatalogMonster(monster));
                    }
                    else
                    {
                        poolMap.TryGetValue(tile.Id, out var poolEntry);
                        cards.Add(SerializeCatalogCard(tile, poolEntry));
                    }
                }
                catch (Exception ex)
                {
                    errors.Add($"Tile {m.Name}: {ex.Message}");
                }
            }
        }

        private static object SerializeCatalogCard(Tile tile, CardPools.CardPoolEntry poolEntry)
        {
            var item = tile as Item;
            var ability = tile as Ability;
            var minion = tile as Minion;

            int rawCost = 0;
            if (item != null) rawCost = item.Cost;
            else if (ability != null) rawCost = ability.Cost;
            else if (minion != null) rawCost = minion.Cost;

            int rawDamage = 0;
            foreach (var eff in tile.EffectsReadOnly)
            {
                rawDamage += eff.DamageAmount;
            }

            int maxDurability = item?.Durability?.Max ?? ability?.Durability?.Max ?? 0;

            return new
            {
                id = tile.Id,
                name = tile.Name,
                tileType = item != null ? "Item" : ability != null ? "Ability" : minion != null ? "Minion" : "Tile",
                itemType = item != null ? item.ItemType.ToString() : null,
                primaryAttribute = item != null ? item.PrimaryAttribute.ToString()
                    : ability != null ? ability.PrimaryAttribute.ToString() : null,
                cost = rawCost,
                damageAmount = rawDamage,
                blockAdded = tile.BlockAdded,
                maxDurability,
                isPiercing = item?.IsPiercing ?? ability?.IsPiercing ?? false,
                isCurse = tile.IsCurse,
                isBlessing = tile.IsBlessing,
                isAcquireable = tile.IsAcquireable,
                isDiscardable = tile.IsDiscardable,
                isReplaceable = tile.IsReplaceable,
                skipInventory = tile.SkipInventory,
                canUseOutOfBattle = ability?.CanUseOutOfBattle ?? true,
                requiresTarget = tile.RequiresTarget,
                isTrap = tile.isTrap,
                isOmittedFromEncyclopedia = tile.IsOmittedFromEncyclopedia,
                description = StateSerializer.SafeGetDescription(tile),
                flavor = tile.Flavor,
                pool = poolEntry == null ? null : new
                {
                    heroClass = poolEntry.HeroClass.ToString(),
                    unlockLevel = poolEntry.UnlockLevel,
                    rarity = poolEntry.Rarity
                },
                minionStats = minion == null ? null : new
                {
                    maxHp = minion.Hp?.Max ?? 0,
                    attack = minion.Attack,
                    armor = minion.Armor
                }
            };
        }

        private static object SerializeCatalogMonster(Monster m)
        {
            return new
            {
                id = m.Id,
                name = m.Name,
                maxHp = m.Hp?.Max ?? 0,
                armor = m.Armor,
                block = m.Block,
                isBoss = m.IsBoss,
                isElite = m.IsElite,
                isQuick = m.IsQuick,
                isOmittedFromEncyclopedia = m.IsOmittedFromEncyclopedia,
                description = m.Description,
                specialDescription = m.SpecialDescription,
                quote = m.Quote,
                attacks = m.Attacks?.Select(a => new
                {
                    name = a.Name,
                    damage = a.Damage,
                    healing = a.Healing,
                    armor = a.Armor,
                    selfDamage = a.SelfDamage,
                    isNoop = a.IsNoop,
                    isQuick = a.IsQuick,
                    isPoisonous = a.IsPoisonous,
                    isWounding = a.IsWounding,
                    isDisarm = a.IsDisarm,
                    details = a.Details?.Select(d => new
                    {
                        type = d.Type.ToString(),
                        value = d.Value,
                        damage = d.Damage,
                        armor = d.Armor,
                        healing = d.Healing,
                        selfDamage = d.SelfDamage,
                        description = d.Description
                    }).ToList()
                }).ToList()
            };
        }

        private static List<object> DumpPerks(List<string> errors)
        {
            var list = new List<object>();
            var methods = typeof(TileFactory).GetMethods(BindingFlags.Public | BindingFlags.Static);
            foreach (var m in methods)
            {
                if (m.ReturnType != typeof(Trait) || m.GetParameters().Length != 0) continue;

                try
                {
                    var perk = TileFactory.PerkById(m.Name);
                    if (perk == null)
                    {
                        errors.Add($"Perk {m.Name}: returned null");
                        continue;
                    }
                    string desc;
                    try { desc = perk.GetDescription(); }
                    catch { desc = perk.Description; }

                    list.Add(new
                    {
                        id = perk.Id,
                        name = perk.Name,
                        description = desc,
                        includedClasses = perk.IncludedClasses,
                        isStartingPerk = perk.IsStartingPerk
                    });
                }
                catch (Exception ex)
                {
                    errors.Add($"Perk {m.Name}: {ex.Message}");
                }
            }
            return list;
        }

        private static List<object> DumpDungeons(List<string> errors)
        {
            var list = new List<object>();
            List<SubDungeon> subDungeons;
            try
            {
                subDungeons = Dungeons.GetAllSubDungeons();
            }
            catch (Exception ex)
            {
                errors.Add($"Dungeons.GetAllSubDungeons: {ex.Message}");
                return list;
            }

            foreach (var sd in subDungeons)
            {
                try
                {
                    if (sd == null) continue;
                    var monsterCounts = new Dictionary<string, int>();
                    if (sd.Deck?.Cards != null)
                    {
                        foreach (var c in sd.Deck.Cards)
                        {
                            if (c == null) continue;
                            monsterCounts[c.Id] = monsterCounts.TryGetValue(c.Id, out int cnt) ? cnt + 1 : 1;
                        }
                    }

                    list.Add(new
                    {
                        id = sd.Id,
                        name = sd.Name,
                        description = sd.Description,
                        tier = sd.Tier,
                        isTutorialDungeon = sd.IsTutorialDungeon,
                        hasBoss = sd.HasBoss(),
                        bossId = sd.Boss?.Id,
                        totalCards = sd.Deck?.Cards?.Count ?? 0,
                        monsters = monsterCounts
                    });
                }
                catch (Exception ex)
                {
                    errors.Add($"Dungeon {sd?.Id ?? "<null>"}: {ex.Message}");
                }
            }
            return list;
        }

        private static object DumpAttackModifierDeck(List<string> errors)
        {
            try
            {
                // AttackModifierDeckFactory.BaseDeck() calls deck.Shuffle() which dereferences
                // CurrentRun.Meta.Rng and throws NullReferenceException outside an active run.
                // Construct the identical 13-card base deck directly without shuffling.
                var cards = new List<AttackModifier>();
                void AddCopies(int attackValue, int count)
                {
                    for (int i = 0; i < count; i++)
                    {
                        cards.Add(new AttackModifier().Attack(attackValue));
                    }
                }
                AddCopies(0, 5);
                AddCopies(1, 3);
                AddCopies(-1, 3);
                AddCopies(2, 1);
                AddCopies(-2, 1);

                return new
                {
                    count = cards.Count,
                    cards = cards.Select(c => new
                    {
                        attackValue = c.AttackValue,
                        details = c.Details?.Select(d => new
                        {
                            type = d.Type.ToString(),
                            value = d.Value
                        }).ToList()
                    }).ToList()
                };
            }
            catch (Exception ex)
            {
                errors.Add($"AttackModifierDeck: {ex.Message}");
                return null;
            }
        }

        private static object DumpConstants(List<string> errors)
        {
            int gemBaseForCompletion = 10;
            try
            {
                var field = typeof(Numbers.Gems).GetField("GEM_BASE_FOR_DUNGEON_COMPLETION", AnyFlags);
                if (field != null)
                {
                    gemBaseForCompletion = (int)field.GetValue(null);
                }
            }
            catch (Exception ex)
            {
                errors.Add($"Numbers.Gems.GEM_BASE_FOR_DUNGEON_COMPLETION: {ex.Message}");
            }

            return new
            {
                hero = new
                {
                    BASE_HP = Numbers.Hero.BASE_HP,
                    BASE_ATTACK = Numbers.Hero.BASE_ATTACK,
                    BASE_DECK_SIZE = Numbers.Hero.BASE_DECK_SIZE,
                    BASE_HP_FROM_DISCARD = Numbers.Hero.BASE_HP_FROM_DISCARD,
                    BASE_COINS_FROM_DISCARD = Numbers.Hero.BASE_COINS_FROM_DISCARD,
                    DUNGEON_COMPLETE_CONSTITUTION_BONUS = Numbers.Hero.DUNGEON_COMPLETE_CONSTITUTION_BONUS,
                    DUNGEON_COMPLETE_INTELLECT_BONUS = Numbers.Hero.DUNGEON_COMPLETE_INTELLECT_BONUS,
                    XP_REQUIRED = Numbers.Hero.XP_REQUIRED
                },
                monsterNumbers = new
                {
                    COINS_PER_MONSTER = Numbers.MonsterNumbers.COINS_PER_MONSTER
                },
                gems = new
                {
                    GEM_PER_UNUSED_ITEM = Numbers.Gems.GEM_PER_UNUSED_ITEM,
                    GEM_BASE_FOR_DUNGEON_COMPLETION = gemBaseForCompletion,
                    GEM_PACK_COST = Numbers.Gems.GEM_PACK_COST,
                    SHOP_COMMON = Numbers.Gems.SHOP_COMMON,
                    SHOP_RARE = Numbers.Gems.SHOP_RARE,
                    SHOP_EPIC = Numbers.Gems.SHOP_EPIC,
                    SHOP_REROLL_COST = Numbers.Gems.SHOP_REROLL_COST
                }
            };
        }
    }
}
