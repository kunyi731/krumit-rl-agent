using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Runtime.ExceptionServices;
using System.Text;
using System.Threading;
using BepInEx;
using Code.dungeon.ui;
using Newtonsoft.Json;
using UnityEngine;
using UnityEngine.SceneManagement;

namespace KrumitBridge
{
    [BepInPlugin(PluginGuid, PluginName, PluginVersion)]
    public class Plugin : BaseUnityPlugin
    {
        public const string PluginGuid = "com.gameagent.krumitbridge";
        public const string PluginName = "KrumitBridge";
        public const string PluginVersion = "0.2.0";
        private const int Port = 17420;

        private TcpListener _listener;
        private Thread _serverThread;
        private volatile bool _running;
        private readonly ConcurrentQueue<Action> _mainThreadQueue = new ConcurrentQueue<Action>();
        private float _targetTimeScale = 1f;
        private bool _muteAudio;
        private float _lastMuteApplyUnscaled = -999f;

        private void Awake()
        {
            _muteAudio = string.Equals(Environment.GetEnvironmentVariable("KRUMIT_MUTE"), "1", StringComparison.OrdinalIgnoreCase);
            if (_muteAudio)
            {
                ApplyMuteState(true);
            }
            Logger.LogInfo($"{PluginName} {PluginVersion} Awake! Starting local bridge on 127.0.0.1:{Port} (mute={_muteAudio})");
            _running = true;
            _serverThread = new Thread(ServerLoop) { IsBackground = true };
            _serverThread.Start();
        }

        private void Update()
        {
            while (_mainThreadQueue.TryDequeue(out var action))
            {
                try
                {
                    action();
                }
                catch (Exception ex)
                {
                    Logger.LogError($"Main-thread dispatch error: {ex}");
                }
            }

            MaintainTargetTimeScale();
            if (_muteAudio && (Time.unscaledTime - _lastMuteApplyUnscaled) >= 0.5f)
            {
                _lastMuteApplyUnscaled = Time.unscaledTime;
                ApplyMuteState(true);
            }
        }

        private static void ApplyMuteState(bool mute)
        {
            try
            {
                FMODUnity.RuntimeManager.GetBus("bus:/").setMute(mute);
            }
            catch { }
            try
            {
                if (mute)
                {
                    FMODUnity.RuntimeManager.GetVCA(Sounds.MUSIC_VCA).setVolume(0f);
                    FMODUnity.RuntimeManager.GetVCA(Sounds.SFX_VCA).setVolume(0f);
                    FMODUnity.RuntimeManager.GetVCA(Sounds.VO_VCA).setVolume(0f);
                }
            }
            catch { }
        }

        private void MaintainTargetTimeScale()
        {
            if (_targetTimeScale <= 0f) return;

            var top = UiStackManager.Peek("main");
            bool inPauseDialog = (top is SettingsDialog)
                || (top is ScoreCalculationDialog)
                || IsActiveObjectPresent<SettingsDialog>()
                || IsActiveObjectPresent<ScoreCalculationDialog>()
                || IsActiveObjectPresent<CloudConflictDialog>();

            if (!inPauseDialog && Math.Abs(Time.timeScale - _targetTimeScale) > 0.001f)
            {
                Time.timeScale = _targetTimeScale;
            }
        }

        private static bool IsActiveObjectPresent<T>() where T : Component
        {
            var obj = UnityEngine.Object.FindObjectOfType<T>();
            return obj != null && obj.gameObject.activeInHierarchy;
        }

        private void OnDestroy()
        {
            _running = false;
            try { _listener?.Stop(); } catch { }
        }

        private void ServerLoop()
        {
            try
            {
                _listener = new TcpListener(IPAddress.Loopback, Port);
                _listener.Start();
                Logger.LogInfo($"[KrumitBridge] Listening on http://127.0.0.1:{Port}/");

                while (_running)
                {
                    var client = _listener.AcceptTcpClient();
                    ThreadPool.QueueUserWorkItem(_ => HandleClient(client));
                }
            }
            catch (SocketException)
            {
                // Expected on shutdown
            }
            catch (Exception ex)
            {
                Logger.LogError($"[KrumitBridge] ServerLoop error: {ex}");
            }
        }

        private void HandleClient(TcpClient client)
        {
            using (client)
            using (var stream = client.GetStream())
            {
                try
                {
                    if (!TryReadHttpRequest(stream, out string method, out string path, out string body))
                    {
                        return;
                    }

                    string json = DispatchOnMainThread(() => RouteRequest(method, path, body));
                    WriteHttpResponse(stream, 200, json);
                }
                catch (Exception ex)
                {
                    Logger.LogError($"[KrumitBridge] HandleClient error: {ex}");
                    string err = JsonConvert.SerializeObject(new
                    {
                        ok = false,
                        error = ex.Message,
                        stack = ex.ToString()
                    });
                    try { WriteHttpResponse(stream, 500, err); } catch { }
                }
            }
        }

        /// <summary>
        /// Reads an HTTP/1.1 request from the stream with exact byte-level Content-Length framing.
        /// </summary>
        private static bool TryReadHttpRequest(NetworkStream stream, out string method, out string path, out string body)
        {
            method = "GET";
            path = "/";
            body = string.Empty;

            var headerBuffer = new MemoryStream();
            var window = new byte[4];
            int headerEndIndex = -1;
            int b;
            while ((b = stream.ReadByte()) != -1)
            {
                headerBuffer.WriteByte((byte)b);
                window[0] = window[1];
                window[1] = window[2];
                window[2] = window[3];
                window[3] = (byte)b;
                if (window[0] == '\r' && window[1] == '\n' && window[2] == '\r' && window[3] == '\n')
                {
                    headerEndIndex = (int)headerBuffer.Length;
                    break;
                }
                if (headerBuffer.Length > 65536)
                {
                    throw new InvalidOperationException("HTTP headers exceeded 64KB limit.");
                }
            }

            if (headerEndIndex <= 0)
            {
                return false;
            }

            string headerText = Encoding.UTF8.GetString(headerBuffer.ToArray());
            string[] lines = headerText.Split(new[] { "\r\n" }, StringSplitOptions.None);
            if (lines.Length == 0 || string.IsNullOrWhiteSpace(lines[0]))
            {
                return false;
            }

            string[] parts = lines[0].Split(' ');
            method = parts.Length > 0 ? parts[0].ToUpperInvariant() : "GET";
            string rawPath = parts.Length > 1 ? parts[1] : "/";
            int queryIndex = rawPath.IndexOf('?');
            path = queryIndex >= 0 ? rawPath.Substring(0, queryIndex) : rawPath;

            int contentLength = 0;
            for (int i = 1; i < lines.Length; i++)
            {
                string line = lines[i];
                if (string.IsNullOrEmpty(line)) break;
                if (line.StartsWith("Content-Length:", StringComparison.OrdinalIgnoreCase))
                {
                    int.TryParse(line.Substring("Content-Length:".Length).Trim(), out contentLength);
                }
            }

            if (contentLength > 0)
            {
                byte[] bodyBytes = new byte[contentLength];
                int offset = 0;
                while (offset < contentLength)
                {
                    int read = stream.Read(bodyBytes, offset, contentLength - offset);
                    if (read <= 0) break;
                    offset += read;
                }
                body = Encoding.UTF8.GetString(bodyBytes, 0, offset);
            }

            return true;
        }

        private string DispatchOnMainThread(Func<string> func)
        {
            string result = null;
            Exception caught = null;
            using (var done = new ManualResetEventSlim(false))
            {
                _mainThreadQueue.Enqueue(() =>
                {
                    try { result = func(); }
                    catch (Exception ex)
                    {
                        caught = ex;
                        Logger.LogError($"[KrumitBridge] Main-thread request exception: {ex}");
                    }
                    finally { done.Set(); }
                });

                if (!done.Wait(TimeSpan.FromSeconds(10)))
                {
                    throw new TimeoutException("Unity main thread did not respond within 10s.");
                }
            }

            if (caught != null)
            {
                ExceptionDispatchInfo.Capture(caught).Throw();
            }
            return result;
        }

        private string RouteRequest(string method, string path, string body)
        {
            if (method == "GET" && path == "/health")
            {
                var scene = SceneManager.GetActiveScene();
                bool ready = scene.name != "LoadScene" && Singleton<Storage>.Instance?.ActiveSave != null;
                string phase = StateSerializer.GetUiPhase();
                bool isBusy = StateSerializer.IsBusy(phase);
                return JsonConvert.SerializeObject(new
                {
                    ok = true,
                    plugin = PluginName,
                    version = PluginVersion,
                    scene = scene.name,
                    sceneIndex = scene.buildIndex,
                    ready,
                    frame = Time.frameCount,
                    timeScale = Time.timeScale,
                    unityVersion = Application.unityVersion,
                    phase,
                    isBusy
                });
            }

            if (method == "GET" && path == "/roots")
            {
                var scene = SceneManager.GetActiveScene();
                var names = new List<string>();
                foreach (var go in scene.GetRootGameObjects())
                {
                    names.Add($"{go.name} (active={go.activeInHierarchy})");
                }
                return JsonConvert.SerializeObject(new { ok = true, scene = scene.name, roots = names });
            }

            if (method == "GET" && path == "/state")
            {
                return StateSerializer.BuildStateJson();
            }

            if (method == "GET" && path == "/dump_catalog")
            {
                return CatalogDumper.DumpCatalogJson();
            }

            if (method == "POST" && path == "/speed")
            {
                try
                {
                    if (!string.IsNullOrWhiteSpace(body))
                    {
                        var req = Newtonsoft.Json.Linq.JObject.Parse(body);
                        if (req.TryGetValue("mute", out var muteTok) && muteTok.Type == Newtonsoft.Json.Linq.JTokenType.Boolean)
                        {
                            _muteAudio = (bool)muteTok;
                            ApplyMuteState(_muteAudio);
                        }
                    }
                }
                catch { }
                return ActionDispatcher.SetSpeed(body, ref _targetTimeScale);
            }

            if (method == "POST" && path == "/new_run")
            {
                return ActionDispatcher.StartNewRun(body);
            }

            if (method == "POST" && path == "/act")
            {
                return ActionDispatcher.ExecuteAction(body);
            }

            if (method == "POST" && path == "/test_scenario")
            {
                return ScenarioRunner.RunScenario(body);
            }

            return JsonConvert.SerializeObject(new { ok = false, error = $"Unknown route: {method} {path}" });
        }

        private static void WriteHttpResponse(NetworkStream stream, int statusCode, string jsonBody)
        {
            byte[] bodyBytes = Encoding.UTF8.GetBytes(jsonBody);
            string statusText = statusCode == 200 ? "OK" : "Internal Server Error";
            string header =
                $"HTTP/1.1 {statusCode} {statusText}\r\n" +
                $"Content-Type: application/json; charset=utf-8\r\n" +
                $"Content-Length: {bodyBytes.Length}\r\n" +
                $"Connection: close\r\n\r\n";
            byte[] headerBytes = Encoding.UTF8.GetBytes(header);
            stream.Write(headerBytes, 0, headerBytes.Length);
            stream.Write(bodyBytes, 0, bodyBytes.Length);
            stream.Flush();
        }
    }
}
