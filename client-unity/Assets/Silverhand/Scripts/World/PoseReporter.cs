using Silverhand.Net;
using Silverhand.Protocol;
using UnityEngine;

namespace Silverhand.World
{
    /// <summary>The user's head, ~15 Hz, sent lossy: a dropped pose is replaced by the next one.</summary>
    public class PoseReporter : MonoBehaviour
    {
        [SerializeField] SilverhandConnection connection;
        [Tooltip("The user's head: the camera rig's centre eye.")]
        [SerializeField] Transform head;
        [SerializeField] float hz = 15f;

        float _next;

        void Update()
        {
            if (!connection.IsConnected || Time.time < _next)
                return;
            _next = Time.time + 1f / hz;
            var head = this.head != null ? this.head : Camera.main.transform;
            var p = head.position;
            var q = head.rotation;
            connection.Send(new HeadPose
            {
                HeadPosition = new Vec3 { X = p.x, Y = p.y, Z = p.z },
                HeadRotation = new Quat { X = q.x, Y = q.y, Z = q.z, W = q.w },
                T = Time.time,
            }, reliable: false);
        }
    }
}
