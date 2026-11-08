using System.Collections.Generic;
using System.Linq;
using Meta.XR.MRUtilityKit;
using Silverhand.Net;
using Silverhand.Protocol;
using UnityEngine;

namespace Silverhand.World
{
    /// <summary>
    /// Tells the Mac what's in the room. Once MRUK has loaded the room from Space Setup, every labelled thing
    /// becomes an anchor with a stable id (label plus index, e.g. couch_1), which is what her tags name
    /// (`&lt;move=sit_on:couch_1&gt;`). Sends hello + room on every (re)connect.
    /// The body looks anchors up here by id.
    /// </summary>
    public class RoomReporter : MonoBehaviour
    {
        [SerializeField] SilverhandConnection connection;
        [Tooltip("Her standing height, metres (sent in hello).")]
        [SerializeField] float avatarHeight = 1.68f;

        public IReadOnlyDictionary<string, MRUKAnchor> Anchors => _anchors;
        public IReadOnlyDictionary<string, List<Pose>> Seats => _seats;

        readonly Dictionary<string, MRUKAnchor> _anchors = new();
        readonly Dictionary<string, List<Pose>> _seats = new();
        Protocol.Room _room;

        void Start()
        {
            connection.Connected += SendAll;
            MRUK.Instance.RegisterSceneLoadedCallback(OnSceneLoaded);
        }

        void OnSceneLoaded()
        {
            Build();
            SendAll();
        }

        void SendAll()
        {
            connection.Send(new Hello { Client = $"quest-unity {Application.version}", AvatarHeight = avatarHeight,
                Capabilities = new List<string> { "action_sequences_v1", "exercise_motor_v1" } });
            if (_room != null)
                connection.Send(_room);
        }

        void Build()
        {
            _anchors.Clear();
            _seats.Clear();
            var room = MRUK.Instance.GetCurrentRoom();
            if (room == null)
            {
                Debug.LogWarning("[Silverhand] no room from Space Setup; she'll have nowhere to go");
                return;
            }
            var counts = new Dictionary<string, int>();
            var anchors = new List<Protocol.Anchor>();
            // Deterministic order, so ids stay the same across launches in the same room.
            foreach (var anchor in room.Anchors.OrderBy(Label).ThenBy(a => Mathf.Round(a.transform.position.x * 10))
                         .ThenBy(a => Mathf.Round(a.transform.position.z * 10)))
            {
                var label = Label(anchor);
                counts[label] = counts.GetValueOrDefault(label) + 1;
                var id = $"{label}_{counts[label]}";
                _anchors[id] = anchor;
                var bounds = WorldBounds(anchor);
                var forward = anchor.transform.forward;
                anchors.Add(new Protocol.Anchor
                {
                    Id = id,
                    Label = label,
                    Center = V(bounds.center),
                    Size = V(bounds.size),
                    Yaw = Mathf.Atan2(forward.x, forward.z) * Mathf.Rad2Deg,
                    Seats = SeatsOf(room, anchor, id),
                });
            }
            _room = new Protocol.Room { Anchors = anchors };
            Debug.Log($"[Silverhand] room: {string.Join(", ", anchors.Select(a => a.Id))}");
        }

        List<Seat> SeatsOf(MRUKRoom room, MRUKAnchor anchor, string id)
        {
            var seats = new List<Seat>();
            foreach (var couch in room.SeatPoses.Where(s => s.couchAnchor == anchor))
            {
                var t = couch.couchAnchor.transform;
                foreach (var local in couch.couchPoses)
                {
                    var pose = new Pose(t.position + t.rotation * local.position, t.rotation * local.rotation);
                    if (!_seats.TryGetValue(id, out var list))
                        _seats[id] = list = new List<Pose>();
                    list.Add(pose);
                    var f = pose.rotation * Vector3.forward;
                    seats.Add(new Seat { Position = V(pose.position), Yaw = Mathf.Atan2(f.x, f.z) * Mathf.Rad2Deg });
                }
            }
            return seats;
        }

        static string Label(MRUKAnchor anchor) => anchor.Label.ToString().Split(',')[0].Trim().ToLowerInvariant();

        /// <summary>The anchor's volume (or plane) as a world-axis-aligned box: size.y is its height.</summary>
        public static Bounds WorldBounds(MRUKAnchor anchor)
        {
            var t = anchor.transform;
            Bounds local;
            if (anchor.VolumeBounds.HasValue)
                local = anchor.VolumeBounds.Value;
            else if (anchor.PlaneRect.HasValue)
                local = new Bounds(anchor.PlaneRect.Value.center, anchor.PlaneRect.Value.size);
            else
                return new Bounds(t.position, Vector3.zero);
            var world = new Bounds(t.TransformPoint(local.center), Vector3.zero);
            for (var i = 0; i < 8; i++)
            {
                var corner = local.center + Vector3.Scale(local.extents,
                    new Vector3((i & 1) == 0 ? -1 : 1, (i & 2) == 0 ? -1 : 1, (i & 4) == 0 ? -1 : 1));
                world.Encapsulate(t.TransformPoint(corner));
            }
            return world;
        }

        static Vec3 V(Vector3 v) => new() { X = v.x, Y = v.y, Z = v.z };
    }
}
