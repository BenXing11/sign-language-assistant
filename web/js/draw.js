// Draws the 21-point hand skeleton on a canvas that sits on top of the video.
//
// The video uses object-fit: cover, so the landmark -> pixel mapping has to
// reproduce that crop exactly. Without it the skeleton drifts off the hand
// whenever the camera's aspect ratio differs from the element's.

const CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

const BONE = "rgba(94, 234, 212, 0.9)";
const BONE_SHADOW = "rgba(4, 12, 14, 0.55)";
const JOINT = "#eef1f5";
const TIP = "#5eead4";

export function createOverlay(canvas, video) {
  const ctx = canvas.getContext("2d");

  function syncSize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    if (!width || !height) return null;

    const pixelWidth = Math.round(width * dpr);
    const pixelHeight = Math.round(height * dpr);
    if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
      canvas.width = pixelWidth;
      canvas.height = pixelHeight;
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { width, height };
  }

  /** Matches CSS object-fit: cover. */
  function mapper(size) {
    const videoWidth = video.videoWidth || 1;
    const videoHeight = video.videoHeight || 1;
    const scale = Math.max(size.width / videoWidth, size.height / videoHeight);
    const drawnWidth = videoWidth * scale;
    const drawnHeight = videoHeight * scale;
    const offsetX = (size.width - drawnWidth) / 2;
    const offsetY = (size.height - drawnHeight) / 2;
    return (point) => [
      offsetX + point.x * drawnWidth,
      offsetY + point.y * drawnHeight,
    ];
  }

  function draw(hands = []) {
    const size = syncSize();
    if (!size) return;

    ctx.clearRect(0, 0, size.width, size.height);
    const toPixels = mapper(size);

    ctx.lineCap = "round";
    ctx.lineJoin = "round";

    for (const landmarks of hands) {
      if (!landmarks || landmarks.length !== 21) continue;

      // Dark halo first so the skeleton stays visible over bright skin.
      ctx.strokeStyle = BONE_SHADOW;
      ctx.lineWidth = 6;
      strokeSkeleton(landmarks, toPixels);

      ctx.strokeStyle = BONE;
      ctx.lineWidth = 2.5;
      strokeSkeleton(landmarks, toPixels);

      for (let i = 0; i < landmarks.length; i += 1) {
        const [x, y] = toPixels(landmarks[i]);
        const isTip = i === 4 || i === 8 || i === 12 || i === 16 || i === 20;
        ctx.beginPath();
        ctx.arc(x, y, isTip ? 5 : 3, 0, Math.PI * 2);
        ctx.fillStyle = isTip ? TIP : JOINT;
        ctx.fill();
      }
    }
  }

  function strokeSkeleton(landmarks, toPixels) {
    ctx.beginPath();
    for (const [from, to] of CONNECTIONS) {
      const [x1, y1] = toPixels(landmarks[from]);
      const [x2, y2] = toPixels(landmarks[to]);
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
    }
    ctx.stroke();
  }

  function clear() {
    const size = syncSize();
    if (size) ctx.clearRect(0, 0, size.width, size.height);
  }

  return { draw, clear };
}
