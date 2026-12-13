import React from 'react'

const STEPS = [
  ['Leaf detection & deskew', 'Otsu on HSV saturation, hole filling, minimum-area rectangle', 'L3, L5, L8'],
  ['Grey conversion', 'Luminance Y = 0.299R + 0.587G + 0.114B', 'L2'],
  ['Illumination & stain removal', 'Background B = closing(I, disc); N = I / B × 255', 'L5, L8'],
  ['Fibre removal (FFT)', '1-D vein-frequency detection + Gaussian notch & band-reject filters', 'L7–8'],
  ['Denoising', 'Non-local means / bilateral / median / Gaussian', 'L7'],
  ['Contrast', 'Power law s = r^γ, optional CLAHE', 'L5, L6'],
  ['Crack & hole repair', 'Opening with a 1×41 line element, elongation test, Telea inpainting', 'L8–9'],
  ['Binarisation', 'Otsu, iterative, Niblack, Sauvola, Wolf, adaptive mean', 'L6, L10'],
  ['Clean-up', 'Remove components that are too small or too large', 'L3, L8'],
  ['Layout analysis', 'Projection profile + autocorrelation → lines; gaps → words; components → glyphs', 'L3, L10'],
  ['Restored outputs', 'Colour view (LAB CLAHE) and clean reading view', 'L6'],
]

const TERMS = [
  ['Ola leaf (පුස්කොළ)', 'Dried leaf of the talipot or palmyra palm. Letters were scratched in with a stylus and rubbed with soot and oil so they appear dark.'],
  ['Binarisation', 'Turning a grey image into only two values: ink (1) and background (0).'],
  ['Local threshold', 'A threshold that changes from place to place, computed from the mean (m) and standard deviation (s) in a window. Sauvola: T = m·(1 + k(s/R − 1)).'],
  ['Notch filter', 'A frequency-domain filter that removes a small spot (and its mirror) in the Fourier spectrum — perfect for a repeating pattern such as leaf veins.'],
  ['Flat-field correction', 'Dividing the image by its estimated background so uneven light and stains disappear.'],
  ['Inpainting', 'Filling damaged pixels using the values around them (Telea fast-marching method).'],
  ['Projection profile', 'Number of ink pixels in each row. Peaks are text lines, valleys are gaps between lines.'],
  ['F-measure', '2PR / (P + R) — combines precision (how many detected ink pixels are real) and recall (how much real ink was found).'],
  ['DRD', 'Distance Reciprocal Distortion — counts wrong pixels, weighted by how visible the mistake is to a human.'],
]

export default function TheoryPage() {
  return (
    <main className="page theory">
      <h2>How OlaLeaf works</h2>
      <p className="muted">Sri Lanka holds thousands of palm-leaf manuscripts on medicine, history and Buddhism. Many are faded, stained and cracked.
        OlaLeaf chains classic image-processing operations from the DS5107 lectures with modern document-analysis methods to make them readable again.</p>
      <div className="flow">
        {STEPS.map(([t, d, l], i) => (
          <div className="flow-step" key={t}>
            <i>{i + 1}</i>
            <div><b>{t}</b><p>{d}</p><span className="tag">{l}</span></div>
          </div>
        ))}
      </div>
      <h2>Key terms</h2>
      <div className="terms">
        {TERMS.map(([t, d]) => <div className="card" key={t}><h4>{t}</h4><p>{d}</p></div>)}
      </div>
      <h2>Why synthetic leaves?</h2>
      <p>Real manuscripts have no “correct answer” image, so accuracy cannot be measured on them. OlaLeaf therefore generates realistic damaged leaves
        (Sinhala text, fibres, veins, faded ink, stains, cracks, binding holes, uneven light, noise, skew, JPEG) where the true text mask is known.
        The same pipeline then runs unchanged on real photographs uploaded by the user.</p>
    </main>
  )
}
