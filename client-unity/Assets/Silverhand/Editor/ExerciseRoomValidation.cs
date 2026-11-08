using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Newtonsoft.Json;
using Silverhand.Body;
using Silverhand.Net;
using Silverhand.Protocol;
using Silverhand.World;
using UnityEditor;
using UnityEngine;
using UnityEngine.AI;

namespace Silverhand.Editor
{
    /// <summary>Real Main-scene controller/sequence checks against loaded MRUK geometry, without AI or a microphone.</summary>
    [InitializeOnLoad]
    public static class ExerciseRoomValidation
    {
        const string Key = "Silverhand.ExerciseRoomValidation";
        static SilverhandConnection _connection;
        static HumanoidBody _body;
        static ExerciseMotor _motor;
        static RoomReporter _room;
        static readonly List<object> Events = new();
        static readonly List<IntentStatus> Statuses = new();
        static readonly List<object> Checks = new();
        static int _phase;
        static float _at;
        static bool _failed;
        static string Dir => Environment.GetEnvironmentVariable("SILVERHAND_EXERCISE_REPORT_DIR") ?? Path.GetFullPath("../data/exercise-room-validation");
        static ExerciseRoomValidation() => EditorApplication.update += Tick;
        public static void Run()
        {
            ProjectSetup.OpenSimulatorScene();
            SessionState.SetBool(Key,true);
            SessionState.SetFloat(Key+".timeout",(float)EditorApplication.timeSinceStartup+240);
            EditorApplication.EnterPlaymode();
        }
        static void Observe(object message)
        {
            if (message is IntentStatus status)
            {
                Statuses.Add(status);
                Events.Add(new { at=Time.time, id=status.Id, status=status.Status, reason=status.Reason });
            }
        }
        static Intent Step(string id,string name) => new Intent { Id=id, Layer=IntentLayer.Locomotion, Action=IntentAction.Exercise, Name=name, Source=IntentSource.Brain };
        static bool Terminal(string id) => Statuses.Any(s => s.Id==id && s.Status is IntentStatusStatus.Done or IntentStatusStatus.Failed or IntentStatusStatus.Interrupted);
        static bool Status(string id,string state) => Statuses.Any(s => s.Id==id && s.Status==state);
        static void Check(string name,bool good) { Checks.Add(new { name,passed=good }); _failed |= !good; Debug.Log($"[Silverhand room exercise] {name}: {good}"); }
        static void Tick()
        {
            if (!SessionState.GetBool(Key,false)) return;
            if (EditorApplication.timeSinceStartup>SessionState.GetFloat(Key+".timeout",0)) { Finish("room test timed out"); return; }
            if (!EditorApplication.isPlaying || EditorApplication.isCompiling || EditorApplication.isUpdating) return;
            try
            {
                if (_body==null)
                {
                    _body=UnityEngine.Object.FindFirstObjectByType<HumanoidBody>();
                    _room=UnityEngine.Object.FindFirstObjectByType<RoomReporter>();
                    _connection=UnityEngine.Object.FindFirstObjectByType<SilverhandConnection>();
                    if (_body==null || _room==null || _connection==null) { _body=null; return; }
                    _connection.EditorMessageSent += Observe;
                    _motor=_body.GetComponent<ExerciseMotor>();
                }
                if (_room.Anchors.Count==0 || (_phase==0 && !_body.GetComponent<NavMeshAgent>().enabled)) return;
                if (_phase==0)
                {
                    // Find an actually navigable and scanned-clear arm/hop area. No clearance bypass here.
                    var floor=_room.Anchors.First(p => p.Key.StartsWith("floor_")).Value;
                    var bounds=RoomReporter.WorldBounds(floor);
                    var agent=_body.GetComponent<NavMeshAgent>();
                    bool found=false;
                    for (var x=bounds.min.x+.5f;x<bounds.max.x-.5f && !found;x+=.4f)
                    for (var z=bounds.min.z+.5f;z<bounds.max.z-.5f && !found;z+=.4f)
                    {
                        if (!NavMesh.SamplePosition(new Vector3(x,bounds.center.y,z),out var hit,.15f,NavMesh.AllAreas)) continue;
                        agent.Warp(hit.position);
                        if (_motor.Begin("arms_overhead",0,_room,out _)) { _motor.Cancel(); found=true; }
                    }
                    if (!found) { Finish("no scanned-clear exercise area in this room"); return; }
                    _at=Time.time+.6f; _phase=1; return;
                }
                if (Time.time<_at) return;
                if (_phase==1)
                {
                    _connection.InjectEditorMessage(new ActionSequence { Id="ordered", Steps=new List<Intent>{Step("right","raise_right_arm"),Step("hop","hop"),Step("up","arms_overhead")} });
                    _phase=2; return;
                }
                if (_phase==2 && Terminal("ordered"))
                {
                    Check("three real exercise steps completed",Status("ordered",IntentStatusStatus.Done));
                    var starts=Statuses.Where(s => s.Status==IntentStatusStatus.Started && new[]{"right","hop","up"}.Contains(s.Id)).Select(s=>s.Id).ToArray();
                    Check("steps start in requested order",starts.SequenceEqual(new[]{"right","hop","up"}));
                    Check("all steps acknowledged completion",new[]{"right","hop","up"}.All(id=>Status(id,IntentStatusStatus.Arrived)));
                    var hold=Step("hold-cancel","arms_overhead"); hold.Duration=8;
                    _connection.InjectEditorMessage(new ActionSequence { Id="cancel-test", Steps=new List<Intent>{hold,Step("never-hop","hop")} });
                    _at=Time.time+1; _phase=3; return;
                }
                if (_phase==3)
                {
                    _connection.InjectEditorMessage(new SpeakingState { State=SpeakingStateState.Interrupted });
                    _at=Time.time+.6f; _phase=4; return;
                }
                if (_phase==4)
                {
                    Check("speech cancels whole plan",Status("cancel-test",IntentStatusStatus.Interrupted));
                    Check("cancelled plan never starts next step",!Status("never-hop",IntentStatusStatus.Started));
                    Check("cancel releases exercise and navigation",!_motor.Running && _body.GetComponent<NavMeshAgent>().enabled);
                    _connection.InjectEditorMessage(new ActionSequence { Id="bad-plan", Steps=new List<Intent>{Step("should-not-run","hop"),Step("bad","backflip")} });
                    Check("invalid plan rejected before any step",Status("bad-plan",IntentStatusStatus.Failed) && !Status("should-not-run",IntentStatusStatus.Started));
                    Finish(null);
                }
            }
            catch(Exception e) { Finish(e.ToString()); }
        }
        static void Finish(string error)
        {
            SessionState.SetBool(Key,false);
            Directory.CreateDirectory(Dir);
            File.WriteAllText(Path.Combine(Dir,"room-sequences.json"),JsonConvert.SerializeObject(new { error, failed=_failed, checks=Checks, events=Events,
                conditions="Actual Main-scene humanoid, MRUK floor/obstacle clearance; no AI or microphone" },Formatting.Indented));
            Debug.Log($"[Silverhand room exercise] finished: {error ?? (_failed ? "check failures" : "all checks passed")}");
            EditorApplication.Exit(error==null && !_failed ? 0 : 1);
        }
    }
}
