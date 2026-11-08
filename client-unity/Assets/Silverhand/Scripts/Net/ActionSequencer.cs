using System;
using System.Collections;
using System.Collections.Generic;
using Silverhand.Protocol;
using UnityEngine;

namespace Silverhand.Net
{
    /// <summary>Runs one acknowledged step at a time, halts on failure, and clears the whole plan on interruption.</summary>
    public sealed class ActionSequencer : MonoBehaviour
    {
        SilverhandConnection _connection;
        Action<object> _deliver;
        Coroutine _routine;
        ActionSequence _plan;
        string _waiting;
        IntentStatus _terminal;
        public bool Running => _plan != null;
        public string LastResult { get; private set; }
        public void Bind(SilverhandConnection connection, Action<object> deliver)
        { _connection = connection; _deliver = deliver; }

        public void Submit(ActionSequence plan)
        {
            Cancel("replaced by another request");
            if (plan.Cancel) return;
            if (plan.Steps == null || plan.Steps.Count == 0 || plan.Steps.Count > 12)
            { Report(plan.Id, IntentStatusStatus.Failed, "sequence needs one to twelve steps"); return; }
            var ids = new HashSet<string>();
            foreach (var step in plan.Steps)
            {
                if (step == null || !Supported(step) || string.IsNullOrEmpty(step.Id) || !ids.Add(step.Id) ||
                    (step.Action == IntentAction.Exercise && (!Motions.All.TryGetValue(step.Name, out var m) || m.Source != MotionSource.Exercise)))
                { Report(plan.Id, IntentStatusStatus.Failed, "sequence contains an invalid step"); return; }
            }
            _plan = plan;
            _routine = StartCoroutine(Run(plan));
        }

        public void Observe(object message)
        {
            if (message is IntentStatus status && status.Id == _waiting &&
                status.Status is IntentStatusStatus.Arrived or IntentStatusStatus.Done or IntentStatusStatus.Failed or IntentStatusStatus.Interrupted)
                _terminal = status;
        }

        static bool Supported(Intent step) => step.Action switch
        {
            IntentAction.Gesture => step.Layer == IntentLayer.Gesture && Motions.All.ContainsKey(step.Name),
            IntentAction.LookAt => step.Layer == IntentLayer.Gaze && step.Target != null,
            IntentAction.WalkTo or IntentAction.SitOn or IntentAction.LeanOn or IntentAction.TurnTo => step.Layer == IntentLayer.Locomotion && step.Target != null,
            IntentAction.Stand or IntentAction.Idle or IntentAction.Exercise => step.Layer == IntentLayer.Locomotion,
            _ => false,
        };

        IEnumerator Run(ActionSequence plan)
        {
            Report(plan.Id, IntentStatusStatus.Started, "");
            // Stop a previous autonomous move before starting the ordered plan.
            _deliver(new Intent { Id = "prepare-" + plan.Id, Layer = IntentLayer.Locomotion, Action = IntentAction.Idle, Source = IntentSource.Brain });
            yield return new WaitForSeconds(0.3f);
            foreach (var step in plan.Steps)
            {
                _waiting = step.Id; _terminal = null;
                _deliver(step);
                var timeout = 35f;
                if (step.Action == IntentAction.Exercise && Motions.All.TryGetValue(step.Name, out var motion))
                    timeout = Mathf.Max(motion.Length, step.Duration) + 5;
                var until = Time.unscaledTime + timeout;
                while (_terminal == null && Time.unscaledTime < until) yield return null;
                if (_terminal == null || _terminal.Status is IntentStatusStatus.Failed or IntentStatusStatus.Interrupted)
                {
                    var reason = _terminal?.Reason ?? "step timed out";
                    Report(plan.Id, _terminal?.Status ?? IntentStatusStatus.Failed, reason);
                    _plan = null; _routine = null; _waiting = null;
                    _deliver(new Intent { Id = "halt-" + plan.Id, Layer = IntentLayer.Locomotion, Action = IntentAction.Idle, Source = IntentSource.Brain });
                    yield break;
                }
            }
            Report(plan.Id, IntentStatusStatus.Done, "all steps completed");
            _plan = null; _routine = null; _waiting = null;
        }

        public void Cancel(string reason = "interrupted by speech")
        {
            if (_plan == null) return;
            var id = _plan.Id;
            if (_routine != null) StopCoroutine(_routine);
            _routine = null; _plan = null; _waiting = null; _terminal = null;
            _deliver(new SpeakingState { State = SpeakingStateState.Interrupted });
            _deliver(new Intent { Id = "cancel-" + id, Layer = IntentLayer.Locomotion, Action = IntentAction.Idle, Source = IntentSource.Brain });
            Report(id, IntentStatusStatus.Interrupted, reason);
        }
        void Report(string id, string status, string reason)
        {
            LastResult = status + (string.IsNullOrEmpty(reason) ? "" : ": " + reason);
            Debug.Log($"[Silverhand sequence] {id}: {LastResult}");
            _connection.Send(new IntentStatus { Id = id, Status = status, Reason = reason });
        }
        void OnDisable() => Cancel("client stopped");
    }
}
