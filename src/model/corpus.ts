/**
 * Built-in training corpora for the character-level MLP language model.
 * Kept self-contained and normalized to lowercase ASCII so the app has zero
 * external asset dependencies while providing rich, learnable 6,000-8,000 char
 * character-level structure.
 */

export type CorpusId = 'cad-manual' | 'names' | 'fables' | 'observatory';

export interface CorpusEntry {
  readonly id: CorpusId;
  readonly label: string;
  readonly description: string;
  readonly text: string;
}

function normalizeCorpus(raw: string): string {
  return raw.trim().replace(/-/g, ' ').replace(/;/g, ',').replace(/\s+/g, ' ');
}

const CAD_MANUAL_CORPUS = normalizeCorpus(`
the plotter draws a line. the line becomes a grid. the grid becomes a plane.
on the plane the network learns to guess the next letter, one step at a time.
each step it reads a little context, makes a guess, measures the loss,
and nudges every weight a tiny bit downhill. the loss falls. the guess sharpens.
the screen glows green. the cursor blinks. the model hums along the vectors.
draw the node. draw the link. draw the pulse. measure twice and cut once.
small models learn small patterns: spaces after words, dots after lines,
the after then, and after and. watch the weights settle into shape.

section one: the drafting plane and the vector carriage.
before any weight is adjusted, the operator zeros the drafting table and checks
the phosphor grid. every axis is drawn in crisp emerald light against a dark
obsidian field. the horizontal rails mark the flow of information from left to
right, while the vertical posts frame each layer slab in orthographic space.
unlike a perspective lens that bends parallel lines toward a distant vanishing
point, the orthographic camera keeps every scale honest. a unit at the front of
the fixture measures the exact same length as a unit at the rear. when the user
orbits the stage or pans across the floor plate, the grid ticks remain steady
under the crosshair. a quartz clock drives the sweep at sixty frames per second,
holding every vector line sharp without flicker or jitter.

section two: the corpus stream and the sliding context window.
language enters the machine as a continuous ribbon of characters. on the left
stand, the corpus column scrolls upward line by line, carrying prose past a bright
amber reticle. at every step, the moving window locks onto three consecutive
letters and projects them along glowing laser guides into the context fixture.
slot one holds the oldest letter, three steps behind the target. slot two holds
the middle letter. slot three holds the immediate neighbor just before the blank
the model must predict. when the cursor reaches the final period of the manual,
the ribbon wraps smoothly back to the opening sentence so the training loop never
stalls. watching the reticle glide across familiar words reveals how local syntax
feeds the network: articles precede nouns, spaces divide syllables, and periods
close a thought before the next clause begins.

section three: the embedding table and the semantic manifold.
computers cannot multiply raw letters directly, so the lookup table converts each
token index into a compact six-dimensional vector. in floor mode, table c lies
flat like a brass drafting plate etched with rows for every character in the
vocabulary and columns for each latent coordinate. positive values glow phosphor
green; negative values burn warm amber. in manifold mode, a live principal
component projection maps those six coordinates into three-dimensional space.
at step zero, the twenty-seven tokens scatter like random dust inside the cage.
after a few hundred updates, structure emerges from the noise. vowels drift toward
a cyan cluster because they occupy interchangeable slots inside syllables.
consonants assemble in a broad emerald cloud, with frequent pairs like t and h or
n and d pulling close along nearest-neighbor edges. spaces and punctuation marks
separate into an amber delimiter zone. faint dotted ghost trails and hollow
diamond checkpoints trace where each character stood over recent steps, allowing
the operator to expand the manifold spread and inspect tight neighborhoods.

section four: concatenation and the hidden activation bank.
once the three context vectors are extracted from table c, they travel along
curved bezier rails and dock into the embed slab as a single eighteen-value input
vector. from there, a dense web of weighted links projects the concatenated code
into twenty-four hidden units. each unit computes a weighted sum of its inputs,
adds a learned bias offset, and passes the pre-activation through a nonlinear
transfer curve. under the default hyperbolic tangent, large magnitudes saturate
smoothly near plus one or minus one, keeping gradients bounded while letting the
unit act as a soft switch for phonetic features. switching the hidden unit to a
rectified linear ramp clamps negative sums to zero and passes positive signals
without ceiling, creating sparse active patterns and sharp corners. a gaussian
error linear unit blends the two behaviors with a smooth curved knee near zero.
removing the nonlinearity altogether reduces the hidden bank to a linear relay,
which quickly exposes why curved decision boundaries matter for language modeling.

section five: the softmax readout and cross-entropy loss.
the hidden activations feed a second weight matrix that scores every candidate
character in the vocabulary. these raw scores, called logits, can take any real
value from deeply negative to strongly positive. the softmax stage exponentiates
each shifted logit and divides by their partition sum so the final output column
forms a valid probability distribution summing to one. a cyan target bracket
marks the true next character from the corpus stream. if the network assigns high
probability to that bracketed token, the negative log likelihood is small and the
loss meter drops quietly. if the network is surprised and puts its mass elsewhere,
the loss spikes and demands a larger correction. perplexity translates that cross
entropy into an intuitive branching factor: a perplexity of twenty-seven means
the model is guessing blindly across the alphabet, whereas a perplexity near five
means it has narrowed each slot down to a handful of plausible continuations.

section six: backpropagation, gradients, and adaptive optimizers.
learning flows backward along the same geometry that carried the forward pass.
at the output layer, the error signal is simply the predicted probability minus
one at the true target and the raw probability everywhere else. by the chain rule,
this residual propagates through the second weight matrix, scales by the local
slope of each hidden activation curve, and splits into gradients for the first
weight matrix and the three active rows of the embedding table. during slow-motion
inspection, reverse amber pulses travel from the embed slab back to table c,
nudging the active token vectors along negative gradient arrows. plain stochastic
gradient descent steps directly downhill at a fixed learning rate. adding momentum
accumulates a velocity buffer that carries weights smoothly across shallow ridges.
root mean square scaling and adam track per-parameter squared gradients so rare
letters like j, q, x, and z receive balanced updates alongside frequent vowels.
when the bandit learning rate policy is enabled, an upper confidence bound router
tests multiple step multipliers online and favors the arm that reduces loss fastest.

section seven: baselines, checkpoints, and calibration checks.
every run begins from a deterministic pseudo-random seed so experiments can be
repeated to the exact bit. the operator may pin a baseline trace, scrub through
saved checkpoints, or toggle a shadow baseline comparator that advances an
unmodified reference network in lockstep on the exact same minibatches. comparing
weight distances and dual loss curves makes subtle architectural choices visible
on the oscilloscope trace. when the loss settles and the generated sample begins
spelling coherent words about grids, vectors, pulses, and planes, calibration is
complete. the workstation holds its glow, ready for the next experiment on the
drafting floor.
`);

const NAMES_CORPUS = normalizeCorpus(`
aaron adam aidan albert alexander alice allison alvin amber amos andrea angela
anita anna annette antonio arthur audrey autumn avery barry becky benjamin
bernard berta beth betty bianca billy blanche bobby brad brandon brendan brett
brianna brittany bruce bryce callie cameron camille cara carla carmen caroline
carrie casey cassidy cathy cecilia celeste chad charlie chase cheryl chloe
christian christine cindy clara clarissa claude clay clifford clint clyde
colby colette colleen colton connor constance cora corey cornelius courtney
crystal cynthia dale dalton damien dan dane danielle dante darby daren darius
darnell darren darryl dave dawn deanna deborah declan della demetrius denise
derek desiree devin dewayne dexter diane dianne dillon dion dixie dolores
domingo dominick don donna donovan doreen dorothy douglas drake duane duncan
dwayne dylan earlene ed edgar edmond edna edwin eileen elaine elena elias
elisa elise eliza ella elliot ellis elmer elsa elton elvin elvis emanuel emery
emilia emily emmanuel enid enrique erica erik erin ernest ernie ervin
esmeralda esteban estelle ethan etta eugenia eunice evan eve everett fabian
fallon fanny felicia felix fernando fiona flora floyd foster frances francine
francisco frankie fred freddie frederick freida fritz gabriela gabrielle gage
gale garret garry gary gayle geneva geoffrey georgia gerald gerard gertrude
gianna gideon gilda gillian ginger giovanni gladys glenda gloria grace grady
grant greg gregory gretchen guadalupe gus guy gwendolyn hailey haley hamilton
hanna hans harley harper harriett harrison harvey haven hayes hazel heather
heidi helena helga henry herman herschel hester hillary holden holly hope
horatio howard hudson hugo hunter ida ike imogene inez ira iris irvin irwin
isabel isabella isaiah isidro israel ivan ivory jace jackie jacob jacquelyn
jada jaden jake jalen jamal jameel jamie jana janelle janette janie janis
jarod jarrett jarvis jasmin jason javier jayce jayla jayne jean jeanie jeanne
jeannie jed jeffery jenifer jennie jenny jeremiah jeri jerold jerri jerry
jesse jessie jewel jill jim jimmy joan joanna joaquin jodi jody joel joey
johanna john johnathon johnny jon jonas jonathon jordan jorge josef josefina
josephine joshua josie jovan joyce juana judah judi judson jules julian
julianna julie juliet julio june justin justine kaden kai kaila kaitlin kaleb
kalyn kara kari karina karl karlee karli karma karter kasey kassidy katelyn
katerina katherine kathie kathryn katie katlyn katy kaya kayden kaylee kayley
kaylie keagan keegan keenan keith kelli kelly kelsie ken kendra kenji kennedy
kenny kenton kenzie kera kerri kerry keyla kia kiana kiera kiersten kim
kimberlee kimberly kinley kira kirby kirsten kirstin kit klaus kody kolton
konnor kory kris krista kristi kristie kristina kristy kurt kyla kylee kyler
kyra laci lacy lafayette lainey laken lamar lance landon laney larissa laura
lauren laurie lawson layne lea leandra leann leanne leigh leilani leland lena
lenora leo leon leonard leonel leopoldo lesa leslie lester letha letitia lewis
lia liana liberty lidia lilia liliana lillie lily lincoln lindsay linnea
lionel lise lita lizbeth lizzie logan lola lonnie lorelei lorena loretta lorna
lottie louella louis louise lowell lucas lucian luciano lucien lucille lucio
lucy luis luke lulu lupe luz lyla lynda lynette lynne mabel mack macy madeline
madison mae maggie maia major malachi malia malinda mamie manny manuela marc
marcela marcelo marcia marcos marcy margaret marge margie margot mari mariah
marian marianne maribel mariel marilyn marina marion marisol maritza mark
marla marlena marley marlon marshall martha martina marva mary mason mathew
matteo mattie maude maureen mauricio maverick max maxwell mayra mckenzie megan
mei melanie melinda melody mercedes meredith merlin merry mia micah michaela
michel michelle miguel mike mila milan miles millicent milo mimi mindy minnie
miranda miriam misty mitchell moira mollie mona monika monroe monty moriah
mortimer moses murphy mya myles myrna myrtle nadia nancy napoleon nasir
natalie natasha nathan nathaniel neal neil nella nelly nestor neva neville nia
nichole nickolas nico nicolas nicolette nikita niklas nikolai nina noah noe
noelia noemi nolan nora norbert norma norris nova nyssa octavio odell odette
ogden olive olivia olympia omer ophelia orin orrin orville osvaldo otis owen
pablo palma paloma pamela pansy paolo parker patrice patrick patti paul
paulette pauline paxton pearl pedro penelope percy perry peter peyton philip
phoebe pia pierre polly portia preston prince prudence quiana quinn quintin
rachel rae rafael raina ramon ramsey randall randolph raquel rasheed raven
raymond reagan rebekah reese reggie reginald reiko rena renato renee reva rey
reynaldo rhett rhoda rian rich richie ricky rihanna rina river robbie robert
roberto robyn rochelle rocky roderick rodney rodrigo roger roland rolf romeo
rona ronan ronnie rory rosalia rosalind rosamond rosanne roscoe roseanne
rosemarie rosetta rosita ross roxane roxy royal ruben rudolf rudy rupert
russell ruth ryan ryker rylee sabina sabrina sadie saige salina salma salvador
sam samara sammy sana sandy santiago sara sarai saskia savanna sawyer scarlett
scotty sebastian selene selma serenity seth shaina shana shania shannon shari
sharon shauna shawna shayla shayne sheena shelby shelley shelton sheridan
sherri sheryl shira shona sibyl sidney sigrid silvana simon simone siobhan
skyla skyler sloane sol sonia sonny sophia soraya spring staci stacy stanford
star starr stefanie stephan stephen steve stevie stone stuart suellen sunni
sunshine susana susannah susie suzanna suzette suzie sybil sylvester sylvie
tabitha tahlia talitha tami tammy tania tanya taryn tatiana taylor ted teena
teresa terra terrell terri tess thad thalia thelma theodora theresa theron
thora tiana tiffany tillie timmy tina tobias todd tomas toni tonya tory tracey
tracie travis trent trevor tricia trinity trisha tristan trudi truman twila
tyler tyree tyron tyson ulysses ursula val valentin valentine valerie vance
vaughn velma vera vern vernon veronica vesta vicki vicky victoria vilma
vincent viola violeta virgil vito viviana vivienne vonda waldo wallace walter
wanda warner waylon weldon wendy wes weston wilber wilbur wilford wilhelmina
willa william willis willy wilmer wilton winfred winnie winston woodrow xander
xena xiomara yasmin yelena yetta yolanda young yuko yvette zachariah zachery
zada zana zane zaria zelda zelma zenaida zenobia zita zofia zona zula zulma
`);

const FABLES_CORPUS = normalizeCorpus(`
the fox and the grapes. one hot summer afternoon a hungry fox wandered along
an orchard lane until he spotted a heavy bunch of purple grapes hanging from a
high wooden trellis. the skins shone in the warm light, and the fox licked his
lips. taking a few quick paces back, he sprinted and leaped with all his might,
missing the lowest vine by a handbreadth. he backed up farther, gathered his
breath, and sprang a second time, then a third, snapping at empty air until his
legs trembled with fatigue. at last he sat down, brushed the dust from his tail,
and walked away muttering to himself. those grapes are surely sour and bitter,
he said, and not fit for a clever fox anyway. it is easy to despise what we
cannot reach.

the tortoise and the hare. a swift hare once mocked a quiet tortoise for his
short steps and heavy shell. do you ever arrive anywhere before sunset, asked
the hare with a laugh. i arrive sooner than you suppose, replied the tortoise.
let us run a race to the old oak tree beside the river and settle the matter.
the hare agreed at once, thinking the contest an amusing joke, and asked the
fox to mark the starting line and judge the finish. at the signal the hare
bolted down the dusty track and vanished around the bend. looking back from a
shady clover bank halfway to the oak, he saw no sign of his slow rival. plenty
of time for a quick nap, he yawned, and curled up beneath a fern. meanwhile the
tortoise plodded steadily forward, step after patient step, never turning aside
and never pausing to boast. he passed the sleeping hare in silence and crossed
the line just as the hare woke with a start and dashed too late down the lane.
slow and steady wins the race.

the lion and the mouse. a great lion lay asleep in the afternoon shade when a
small field mouse ran across his paw by mistake. waking with a roar, the lion
clapped his heavy forefoot over the tiny creature and prepared to crush her.
please spare my life, cried the trembling mouse. i meant no harm, and if you
show me mercy today, perhaps one day i may repay your kindness. the lion laughed
at the notion that so small a beast could ever aid the king of the forest, yet
he lifted his paw and let the mouse scamper away. not many weeks later, hunters
spread a stout rope net across the woodland trail, and the lion blundered into
the snare. the more he struggled and roared, the tighter the knotted cords drew
around his flanks. hearing his distant cries, the little mouse hurried through
the grass, found the trapped lion, and set to work with her sharp teeth. strand
by strand she gnawed through the thickest rope until a wide gap opened and the
lion stepped free. even the smallest friend may prove a mighty ally.

the crow and the pitcher. after a long dry season a thirsty crow found a tall
earthenware pitcher standing beside a garden wall. peering inside, he saw a
shallow pool of cool water near the bottom, far below the reach of his short
beak. he tried to tilt the jar, then tried to crack its clay side, but the
vessel was heavy and strong. ready to give up in despair, the crow noticed a
scatter of smooth pebbles gleaming in the gravel at his feet. picking up one
stone in his bill, he dropped it into the pitcher. then he fetched another, and
another, working with calm persistence until dozens of pebbles filled the base
of the jar. with every stone the water rose a fraction higher, until at last it
reached the narrow rim and the crow drank his fill. necessity and patience
discover a path where strength alone fails.

the ant and the grasshopper. all through the bright days of summer, a colony of
ants marched back and forth along the meadow path, hauling grains of wheat and
barley into their dry underground storehouse. nearby, a cheerful grasshopper
perched on a blade of grass, tuning his wings and singing melodies to the warm
breeze. why toil so fiercely on a fine morning, he called to a passing ant.
come rest in the sun and enjoy the music. we are storing grain for the cold
months ahead, answered the ant without breaking stride, and you would be wise
to gather provisions as well. winter is far away, laughed the grasshopper, and
there is food enough today. soon the autumn frost stripped the fields bare and
deep snow blanketed the meadow. shivering and hungry, the grasshopper knocked at
the ant door and begged for a crumb of grain. what were you doing all summer
while we worked, asked the ants. i was singing songs from dawn to dusk, he said.
then you may dance through the winter, they replied. prepare today for the
wants of tomorrow.

the wind and the sun. the north wind and the warm sun once argued over which of
them held the greater power. while they debated, a traveler came walking down
the valley road wrapped in a thick wool cloak. let us test our strength on that
wayfarer, suggested the sun. whichever of us can persuade him to remove his
cloak shall be declared the victor. the wind went first and blew a fierce icy
gale across the hillside. branches snapped and dust swirled, yet the harder the
wind howled, the tighter the traveler clutched his coat around his shoulders.
at last the wind grew weary and yielded his turn. then the sun stepped out from
behind a gray cloud and poured gentle golden warmth down upon the road. soon the
traveler loosened his collar, wiped his brow, and slipped off the heavy cloak
to carry it over his arm. gentle persuasion succeeds where rough force fails.

the shepherd boy and the wolf. a young shepherd watched his village flock on a
quiet green slope above the valley. growing bored with the long silent hours,
he thought of a trick to stir up excitement. wolf, wolf, he shouted at the top
of his lungs, a wolf is chasing the sheep. the farmers dropped their spades and
ran up the hillside to help, only to find the flock grazing peacefully and the
boy laughing at their alarm. do not cry wolf when there is no wolf, they warned
him sternly as they trudged back down the hill. a few days later he played the
same prank again, and once more the angry villagers climbed the slope for
nothing. the very next evening a real gray wolf crept out from the pine woods
and lunged toward the lambs. terrified, the boy screamed wolf as loudly as he
could, waving his staff in the dusk. down in the village the farmers heard his
cries, shook their heads, and stayed by their hearths, certain it was another
foolish jest. a liar is not believed even when he speaks the truth.

the town mouse and the country mouse. a modest country mouse once invited his
cousin from the city to share a simple supper in his cozy burrow beneath a
hedgerow. he set out dried peas, toasted oats, and sweet roots, offering the
best of his pantry with a warm heart. the town mouse nibbled politely and then
sighed. how can you bear such a plain quiet life, cousin, he asked. come home
with me to the city and taste fine cheese, honey cakes, and roasted figs every
night. curious to see the grand halls, the country mouse followed his cousin
across the fields and slipped into a gleaming marble dining room after dark.
the table stood heaped with rich pastries and fruit, and the two mice began to
feast. suddenly heavy boots echoed in the corridor, great doors swung wide, and
two barking hounds bounded into the chamber. the terrified mice darted into a
tiny crack behind the wainscot, hearts pounding until the room fell quiet again.
as soon as the coast was clear, the country mouse packed his bundle and bade
his cousin farewell. better a modest crust in peace and safety than a banquet
eaten in constant fear.
`);

const OBSERVATORY_CORPUS = normalizeCorpus(`
observatory field log: dome four, ridge station, clear sky calibration.
at twilight the brass shutter rolls open and cold mountain air settles through
the iron lattice of the telescope pier. the observer checks the sidereal clock,
winds the weight drive, and verifies that the polar axis aligns with the north
celestial pole within two arcseconds. faint mist clears from the western basin,
leaving deep indigo overhead and crisp pinpoint stars down to the horizon.
every entry in this journal records instrument position, seeing steadiness,
spectral lines, and orbital drift across the meridian.

entry one: meridian transit and clock drift.
when a bright reference star crosses the central spider wire of the reticle,
the observer taps the telegraph key to stamp the chronograph tape. comparing
the recorded transit time against the ephemeris reveals how far the pendulum
clock has drifted since the previous clear night. thermal contraction in the
brass rod speeds the beat by a fraction of a second whenever frost coats the
dome ribs. by logging six transits across different declinations, the station
separates true clock error from slight flexure in the cast iron mounting tube.
precision in astronomy begins with patient bookkeeping and steady glass.

entry two: the refractor lens and chromatic focus.
the twelve-inch achromatic objective combines crown glass and flint glass ground
to matching radii so red and blue rays converge near a common focal plane.
turning the vernier rack advances the brass drawtube by tenths of a millimeter
until airy diffraction rings appear concentric around a first-magnitude star.
on turbulent nights the disk boils and splits into dancing speckles as warm
valley currents cross the ridge. on calm nights the rings hang motionless like
etched green vectors on a dark drafting sheet, letting the micrometer split
close binary pairs separated by less than a single arcsecond of sky.

entry three: planetary sketches and orbital parallax.
jupiter climbs past the eastern ridge with four bright moons strung like beads
along its equatorial plane. dark belts cross the ochre disk, and a pale oval
rotates steadily toward the central meridian over three hours of watching.
farther west, saturn floats inside a tilted ellipse of icy rings, casting a
clean dark shadow across its southern hemisphere. measuring the apparent shift
of nearby stars six months apart as earth swings from one side of its orbit to
the other yields trigonometric parallax, the first rung of the cosmic distance
ladder. small angles measured with great care unlock vast spans of space.

entry four: nebulae, clusters, and faint deep-sky beacons.
sweeping southward along the winter milky way, the wide-field finder frames
open clusters where hundreds of young blue stars glow inside wisps of pale gas.
in orion, four tight stars form a crisp trapezium embedded in a luminous cloud
shaped like unfurled wings. switching to a narrow prism spectroscope splits the
starlight into a ribbon of color crossed by dark absorption lines. hydrogen,
helium, sodium, and iron each imprint an unmistakable barcode at fixed
wavelengths, proving that distant suns obey the exact same physics as flames in
a terrestrial laboratory. even faint fuzzy galaxies reveal slight red shifts
when their dark lines slide toward longer wavelengths on the photographic plate.

entry five: photographic plates and guided exposures.
capturing dim nebulae requires holding a glass emulsion steady on the same star
for two hours while earth rotates beneath the dome. the observer peers through
an illuminated guide eyepiece, keeping a target star centered on the glowing
crosshair with tiny nudges to the slow-motion worm gear. any sudden jar or gust
of wind turns sharp stellar points into tiny streaks across the silver grains.
when the shutter finally closes before dawn, the plate is carried down to the
darkroom bath, where pale spiral arms and dust lanes emerge slowly out of the
chemical tray like a hidden blueprint coming into focus.

entry six: variable stars and periodic light curves.
not every beacon in the heavens shines with constant brightness. cepheid
variables swell and contract in steady rhythmic pulses, brightening swiftly and
fading more gradually over cycles of days or weeks. by comparing a variable star
against nearby constant comparison stars of known magnitude, the observer plots
a smooth periodic curve in the logbook. because the pulsation period correlates
tightly with intrinsic luminosity, these rhythmic stars serve as standard
candles across neighboring galaxies. eclipsing binaries tell another story:
sharp symmetric dips appear whenever a dimmer companion glides directly in
front of a brighter primary sun.

entry seven: comets, meteors, and small bodies of the outer ring.
just before first light, a faint comet lifts above the eastern pines with a
condensed fuzzy coma and a straight ion tail pointing away from the rising sun.
three positional measures spaced across consecutive evenings suffice to fit a
parabolic arc and predict where the visitor will travel next month. overhead,
swift august meteors scratch brief emerald trails across the zenith as tiny
grains of cometary dust vaporize high in the upper atmosphere. every streak
lasts less than a second, yet its radiant point back-projects cleanly to the
parent orbit.

entry eight: lunar craters, terminator shadows, and rilles.
near first quarter, low oblique sunlight drags razor sharp black shadows across
the crater floors of the moon. every terraced wall and central peak stands out
in stark relief along the terminator, revealing subtle lava plains and winding
rilles that vanish completely under the flat glare of full moon. by timing the
exact moment a bright summit catches the first ray of dawn, the observer checks
the height of lunar ridges using simple geometry and a calibrated filar reticle.

entry nine: closing the dome and archiving the plates.
as violet light brightens the eastern horizon and the faintest stars dissolve
into morning air, the observer parks the tube vertical, caps the objective lens,
and rolls the heavy shutter closed against the coming sun. brass verniers are
wiped dry, barometer pressure and air temperature are entered beside the final
timestamp, and each glass plate is sleeved and numbered in the oak cabinet.
like any careful instrument, the observatory turns raw faint signals into
ordered coordinates, one quiet measurement after another.
`);

export const DEFAULT_CORPUS_ID: CorpusId = 'cad-manual';

export const CORPUS_CATALOG: readonly CorpusEntry[] = [
  {
    id: 'cad-manual',
    label: 'CAD-1 Manual',
    description: 'Expanded VML // CAD-1 1980s vector-workstation technical manual.',
    text: CAD_MANUAL_CORPUS,
  },
  {
    id: 'names',
    label: 'Names Lexicon',
    description: 'Karpathy makemore-style lowercase name list (27-token a-z + space vocab).',
    text: NAMES_CORPUS,
  },
  {
    id: 'fables',
    label: 'Aesop Fables',
    description: 'Classic public-domain Aesop fables in rhythmic lowercase English prose.',
    text: FABLES_CORPUS,
  },
  {
    id: 'observatory',
    label: 'Observatory Log',
    description: 'Astronomical observatory field notes on optics, transits, and spectra.',
    text: OBSERVATORY_CORPUS,
  },
];

export const DEFAULT_CORPUS = CAD_MANUAL_CORPUS;

export function isCorpusId(value: unknown): value is CorpusId {
  return CORPUS_CATALOG.some((c) => c.id === value);
}

export function getCorpusEntry(id: string | undefined): CorpusEntry {
  return CORPUS_CATALOG.find((c) => c.id === id) ?? CORPUS_CATALOG[0];
}

/** Character vocabulary with index lookups. */
export class Vocabulary {
  readonly tokens: readonly string[];
  private readonly lookup: Map<string, number>;

  constructor(text: string) {
    this.tokens = Array.from(new Set(text)).sort();
    this.lookup = new Map(this.tokens.map((t, i) => [t, i]));
  }

  get size(): number {
    return this.tokens.length;
  }

  encode(text: string): Int32Array {
    const out = new Int32Array(text.length);
    for (let i = 0; i < text.length; i++) {
      const idx = this.lookup.get(text.charAt(i));
      if (idx === undefined) throw new Error(`Unknown token ${JSON.stringify(text.charAt(i))}`);
      out[i] = idx;
    }
    return out;
  }

  decode(indices: ArrayLike<number>): string {
    let s = '';
    for (let i = 0; i < indices.length; i++) s += this.tokens[indices[i]] ?? '?';
    return s;
  }
}
