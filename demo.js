const SIZE = 32;
const $ = (id) => document.getElementById(id);
const percent = (value) => `${Math.round(value * 100)}%`;

function softmax(scores) {
  const top = Math.max(...scores);
  const powers = scores.map((score) => Math.exp(score - top));
  const sum = powers.reduce((a, b) => a + b, 0);
  return powers.map((power) => power / sum);
}

// Cut out the middle square and make it 32 x 32, in halves so that no detail is skipped.
function shrink(image) {
  const side = Math.min(image.width, image.height);
  let source = image;
  let x = (image.width - side) / 2;
  let y = (image.height - side) / 2;
  let from = side;
  for (;;) {
    const to = from / 2 > SIZE ? Math.floor(from / 2) : SIZE;
    const canvas = document.createElement('canvas');
    canvas.width = canvas.height = to;
    const context = canvas.getContext('2d', { willReadFrequently: true });
    context.fillStyle = '#fff'; // behind transparent pictures
    context.fillRect(0, 0, to, to);
    context.imageSmoothingQuality = 'high';
    context.drawImage(source, x, y, from, from, 0, 0, to, to);
    if (to === SIZE) return canvas;
    source = canvas;
    from = to;
    x = y = 0;
  }
}

function toInput(canvas) {
  const { data } = canvas.getContext('2d').getImageData(0, 0, SIZE, SIZE);
  const pixels = SIZE * SIZE;
  const input = new Float32Array(3 * pixels);
  for (let i = 0; i < pixels; i += 1) {
    for (let color = 0; color < 3; color += 1) input[color * pixels + i] = data[i * 4 + color] / 255;
  }
  return new ort.Tensor('float32', input, [1, 3, SIZE, SIZE]);
}

let classes = [];
let session = null;
let latest = 0;

function showGuesses(chances) {
  const best = chances.map((chance, i) => ({ chance, name: classes[i] })).sort((a, b) => b.chance - a.chance);
  $('answer').textContent = `${best[0].name}, ${percent(best[0].chance)}`;
  $('bars').replaceChildren(...best.slice(0, 5).map(({ chance, name }) => {
    const row = document.createElement('li');
    const label = document.createElement('span');
    label.textContent = name;
    const track = document.createElement('i');
    const bar = document.createElement('b');
    bar.style.width = percent(chance);
    track.append(bar);
    const value = document.createElement('span');
    value.textContent = percent(chance);
    row.append(label, track, value);
    return row;
  }));
}

async function classify(blob) {
  latest += 1;
  const turn = latest;
  $('message').textContent = '';
  try {
    const image = await createImageBitmap(blob);
    const small = shrink(image);
    $('seen').getContext('2d').drawImage(small, 0, 0);
    session ??= ort.InferenceSession.create('model.onnx', { executionProviders: ['wasm'] });
    const { scores } = await (await session).run({ image: toInput(small) });
    if (turn === latest) showGuesses(softmax([...scores.data]));
  } catch (error) {
    console.error(error);
    if (turn === latest) $('message').textContent = 'This picture could not be read. Try a JPG or PNG file.';
  }
}

function drawConfusion(result) {
  const table = $('confusion');
  const head = table.createTHead().insertRow();
  head.append(document.createElement('td'));
  const heading = (text, scope) => {
    const cell = document.createElement('th');
    cell.scope = scope;
    cell.textContent = text;
    return cell;
  };
  result.classes.forEach((name) => head.append(heading(name, 'col')));
  const body = table.createTBody();
  result.confusion.forEach((row, truth) => {
    const line = body.insertRow();
    line.append(heading(result.classes[truth], 'row'));
    row.forEach((count, guess) => {
      const cell = line.insertCell();
      cell.textContent = count;
      cell.title = `${count} of 1,000 pictures of "${result.classes[truth]}" were called "${result.classes[guess]}"`;
      if (truth === guess) cell.className = 'right';
      else cell.style.setProperty('--wrong', `${Math.min(count / 100, 1) * 75}%`);
    });
  });
}

const load = async (url) => {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: ${response.status}`);
  return response;
};

async function start() {
  const result = await (await load('results.json')).json();
  classes = result.classes;
  $('accuracy').textContent = `${(result.accuracy * 100).toFixed(1)}%`;
  drawConfusion(result);
  $('samples').append(...classes.map((name) => {
    const button = document.createElement('button');
    button.type = 'button';
    const image = document.createElement('img');
    image.src = `samples/${name}.png`;
    image.alt = name;
    button.append(image);
    button.addEventListener('click', async () => classify(await (await load(image.src)).blob()));
    return button;
  }));
  $('file').addEventListener('change', (event) => {
    if (event.target.files[0]) classify(event.target.files[0]);
    event.target.value = '';
  });
  const drop = $('drop');
  drop.addEventListener('dragover', (event) => { event.preventDefault(); drop.classList.add('over'); });
  drop.addEventListener('dragleave', () => drop.classList.remove('over'));
  drop.addEventListener('drop', (event) => {
    event.preventDefault();
    drop.classList.remove('over');
    if (event.dataTransfer.files[0]) classify(event.dataTransfer.files[0]);
  });
  classify(await (await load('samples/ship.png')).blob());
}

start().catch((error) => {
  console.error(error);
  $('message').textContent = 'The model could not be loaded. Open the page through a web server, not as a file.';
});
