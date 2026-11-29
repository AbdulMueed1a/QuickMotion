function helpContent() {
  return `<section class="utility-page"><h1 class="page-title">Help</h1><p class="page-subtitle">From a video to a BVH motion file.</p>
  <div class="utility-panel"><h2>Create your first capture</h2><ol class="steps">
  <li>Open <a href="/capture" data-route="/capture">New capture</a> and choose a video or drop it into the upload area.</li>
  <li>Use the default camera setting for fixed-camera footage. Choose Moving camera when the camera moves during the clip.</li>
  <li>Your capture appears in the library while it processes. You can leave its page and return later.</li>
  <li>When it is ready, play or scrub the video. The skeleton follows the same timeline. Choose a front, side or angled view, or drag to rotate and scroll to zoom. With the skeleton focused, arrow keys rotate and +/− zoom.</li>
  <li>Select Download BVH. Import the file into your animation software. Character rigging and retargeting happen there.</li></ol></div>
  <div class="utility-panel"><h2>Choosing footage</h2><p>MP4, MOV and AVI are supported, up to 2 GB. Keep one person clearly visible, preferably with their whole body in frame. Steady footage and good lighting help. Difficult movement or partial occlusion is not automatically rejected.</p><p>New captures use CUDA GPU acceleration for preprocessing when a CUDA PyTorch runtime and NVIDIA GPU are available, or CPU otherwise. You can also force CPU or GPU (when available) from the Device selector. Keep the app open until processing finishes. Existing identical uploads reuse their saved result.</p></div>
  <div class="utility-panel"><h2>Common questions</h2>
  <details><summary>What happens when I upload the same video again?</summary><p>The app compares the video contents, so renaming it still finds the saved result. Choosing a different camera setting creates a separate capture.</p></details>
  <details><summary>Why was my video rejected?</summary><p>An empty, damaged or unreadable file cannot be processed. Re-export it as MP4 and try again. If no person is detected, use footage with a clearly visible person. Difficult lighting or occlusion can affect recovery without making the video invalid.</p></details>
  <details><summary>Can I remove a capture and get it back?</summary><p>Remove from library hides it. Its cached files are preserved; uploading the same video restores it.</p></details>
  <details><summary>How does the system check work?</summary><p>Graphics hardware and CUDA runtime support (in the active Python environment or an adjacent <code>runtime_gpu</code> environment) are checked once for this computer and runtime. Open System status and choose Recheck after changing hardware or drivers. Detecting an NVIDIA card without a CUDA-enabled PyTorch runtime still runs captures on CPU.</p></details>
  <details><summary>What affects the motion quality?</summary><p>One video cannot fully reveal hidden depth. Occlusion, blur and framing can affect the recovered motion. Inspect the whole clip from several skeleton angles. Finger motion is not estimated.</p></details>
  </div></section>`;
}
