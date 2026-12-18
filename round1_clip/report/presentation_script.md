# Presentation prep: CLIP half

Part 1 explains the project in plain words, so you understand it yourself.
Part 2 is the script you say out loud, slide by slide.
Part 3 has answers to likely questions.

Every number here comes from our real runs (`report/main_table.csv`, `report/report_numbers.json`).

---

## Part 1: The whole project, explained simply

### The big question
Imagine you teach a kid to recognise buildings using photos taken from space: airports, farms, houses, stadiums. You teach them with photos from 2002 to 2013. Then you test them on photos from 2016 and 2017. Does the kid still do well? What if most practice photos were of Europe and America, and the test includes lots of Africa?

That is **distribution shift**: the test world looks different from the practice world. A model that does great on familiar photos can drop a lot on unfamiliar ones.

### The dataset: FMoW-WILDS
- Satellite photos of buildings and land, in **62 categories** (airport, hospital, single-family house, place of worship, and so on).
- **Training photos come from older years.** The hard test set, called **OOD** ("out of distribution"), comes from **2016–2017**.
- There is also an **ID** ("in distribution") test set from the same years as training. It's the easy test.
- We report four scores:
  1. **ID accuracy**: the easy test.
  2. **OOD accuracy**: the hard test.
  3. **Worst-region accuracy**: the score on whichever continent the model does worst on. This is the fairness number.
  4. **Worst-year accuracy**: the score on the hardest year.

### The model: CLIP
CLIP is a big AI made by OpenAI. It learned from 400 million internet pictures with captions, so it already "knows" a lot about images. We use the ViT-B/16 version.

Our project asks: **what's the best way to teach this already-smart model a new job, satellite photos, without it falling apart on the hard test?** My teammate Arjun does the same experiments with a different model, DINOv2. Comparing the two answers the title question: does what works for CLIP also work for other models?

### The five ways of teaching it
Think of CLIP as a student who already knows a lot.

1. **Zero-shot.** No teaching at all. We just tell it the category names ("a satellite photo of an airport") and let it guess. It's like taking a test on a subject you never studied.
2. **Linear probe (LP).** Freeze the student's brain and only train a tiny new "answer sheet" layer on top. It's cheap and safe, but the model can't learn new tricks.
3. **Fine-tuning (FT).** Let the whole brain change while it studies satellite photos. This is the most powerful option, but the student may "forget" some of its general knowledge and become worse at unfamiliar things.
4. **LP-FT.** First do the linear probe, then fine-tune. The idea is that starting with a good answer sheet means the brain gets pushed around less and forgets less.
5. **WiSE-FT** (weight averaging). Take the brain *before* studying and the brain *after* studying, and blend them, like mixing paint. The setting **α** says how much of the "after" brain to use: α=0 is the original and α=1 is fully fine-tuned. A blend often keeps the best of both.

### The fair-play rules we followed
- **We never peeked at the hard test** to pick settings. Choices like α were made on a separate validation set from the training years (the "ID-val" choice). For interest, we also show what you'd pick using a validation set from the shifted years (the "OOD-val" choice), labelled separately.
- **Three random seeds** (0, 1, 2) for every training run, so we can tell real differences from luck.
- **Our scoring matches the official WILDS scorer** to within 0.00000003.

### What we found (the story)
1. **Fine-tuning helps a lot.** The hard-test score goes from 23% with no teaching to about 60% with fine-tuning.
2. **The fancy tricks barely help.** LP-FT is slightly *worse* than plain fine-tuning here. WiSE-FT adds about 1 point at most.
3. **Every trained model fails badly on Africa.** It sits about 24 points below the next-worst continent.
4. **Why Africa? The model learned a shortcut from the training data.** In training, Africa photos were mostly places of worship (36%) and almost never single-family houses (3%). In the test, a quarter of Africa photos (26%) are houses. So the model sees an African house and says "place of worship". It's like a kid who only ever saw red apples guessing that every red fruit is an apple.
5. **The "2017 got harder" effect is mostly an illusion.** 2017 just has far more Africa photos. Remove Africa and the drop almost disappears.

---

## Part 2: The script (about 6–7 minutes)

> Tip: the **bold** parts are the sentences to land. Pause after each one.

### Slide 1: Title (≈20 s)
"Hi, I'm Parthav. Our project is *Does Robust Fine-Tuning Transfer Beyond CLIP?* We study WiSE-FT and LP-FT under satellite distribution shift. I'll present the CLIP half, and Arjun will present DINOv2."

### Slide 2: The problem (≈45 s)
"Models are trained on one slice of the world and then used in another. In FMoW-WILDS, the task is to classify satellite images into 62 land-use categories. Training images come from 2002 to 2013, and the out-of-distribution test is 2016 to 2017. The regions are also unbalanced: for example, Africa is only 2% of training but 12% of the OOD test.

So we report four numbers: ID accuracy, OOD accuracy, **worst-region accuracy, which is our fairness metric**, and worst-year accuracy."

### Slide 3: The methods (≈60 s)
"We start from OpenAI's CLIP ViT-B/16, which was pre-trained on 400 million image–text pairs. We compare five ways to adapt it.

- **Zero-shot**: no training. We just prompt it with the class names.
- **Linear probe**: freeze the backbone and train only a linear classifier.
- **Full fine-tuning**: update all the weights.
- **LP-FT**: linear probe first, then fine-tune. This is meant to distort the pretrained features less.
- **WiSE-FT**: average the weights of the model before and after fine-tuning, with a mixing coefficient alpha.

LP-FT and WiSE-FT were both proposed to make fine-tuning more robust to distribution shift. **Our question is whether they actually help on satellite data.**"

### Slide 4: Setup and fairness (≈40 s)
"A few rules kept this honest.
- All hyperparameters and alpha are chosen on **in-distribution validation only**. We never tune on the test set.
- We also show the alpha that OOD validation would pick, clearly labelled.
- Every training run uses three seeds, and we report mean and standard deviation plus bootstrap confidence intervals.
- We checked our metrics against the official WILDS evaluator, and they match to within 3 × 10⁻⁸.

Everything ran on a single 8 GB laptop GPU: about six and a half hours in total."

### Slide 5: Main results (≈75 s)
*(Show the main table.)*

"Here are the main results.
- Zero-shot CLIP gets 21% ID and 23% OOD, so it doesn't know satellite imagery well out of the box.
- The linear probe reaches 48% ID and 43% OOD.
- **Full fine-tuning is the big jump: 67.5% ID and 59.5% OOD.** That is within about 1 point of the published number for this model.
- **LP-FT is slightly *worse* than plain fine-tuning**: 58.1 OOD and 36.6 worst-region, versus 59.5 and 37.5. With our shared training recipe, the LP start didn't buy any robustness. Note that the published LP-FT result is higher than ours, so our recipe may simply suit LP-FT less. We flag that as a limitation.
- **WiSE-FT gives a small gain.** The best blend reaches 60.7% OOD, about 1.2 points above fine-tuning. But validation from the training years picks alpha = 1, which is just plain fine-tuning. So in a strict setting, **the gain is small and hard to select for.**"

### Slide 6: WiSE-FT curve (≈30 s)
*(Show the WiSE curve figure.)*

"This is the WiSE-FT curve. As alpha goes from zero-shot to fine-tuned, accuracy rises almost all the way. The peak is around alpha 0.8, but it's flat near the top. **Weight averaging doesn't create the large robustness gains here that it shows on ImageNet-style shifts.**"

### Slide 7: Where it fails: Africa (≈75 s)
*(Show the region figure.)*

"Following the TA's suggestion, we dug into *where* the models fail. The answer is very clear: **Africa is the worst region for every trained model, about 24 points below the next-worst region.** Fine-tuned CLIP gets about 37.5% there.

Why? It's a **label shift**. In training, 36% of the African images are 'place of worship' and only 3% are single-unit houses. In the OOD test, 26% of African images are houses. The model learned a shortcut: 'Africa means place of worship.' **Fine-tuned CLIP calls 43% of African houses a place of worship**, and gets only 10% of them right, compared with 42% for houses elsewhere.

Two things make this interesting.
- Zero-shot CLIP, which never saw the training labels, **never** makes this mistake. So the bias comes from the training data, not from CLIP itself.
- The linear probe on *frozen* features already makes the same mistake, 54% of the time. So the shortcut is learned by the classifier on top, not created by changing the features. **That may be why LP-FT and WiSE-FT, which protect the features, can't fix it.** This is a hypothesis, not something we've proven."

### Slide 8: The year effect is mostly region mix (≈30 s)
*(Show the year figure.)*

"At first, 2017 looks much harder than 2016: fine-tuning drops from 61.4% to 54.8%. But Africa's share of the test images jumps from 7% to 24% between those years. **If we remove Africa, the drop shrinks from 6.6 points to 2.7.** So most of the 'time shift' is really a change in which regions are in the test set."

### Slide 9: Takeaways and limitations (≈40 s)
"Three takeaways.
1. Fine-tuning CLIP is a big win on satellite data, from 23% to about 60% OOD.
2. **LP-FT and WiSE-FT give little or no robustness gain here**, and selecting WiSE-FT's alpha without test data gives just plain fine-tuning.
3. **The real failure is a label shortcut in Africa**, which these methods don't address. It probably needs region-aware data or re-weighting.

Limitations:
- We used one fixed training recipe without a sweep.
- The confidence intervals come from one seed.
- Some per-class Africa counts are small.

Arjun will now show whether DINOv2 behaves the same way."

---

## Part 3: Likely questions

**"Why is LP-FT worse than in the paper?"**
"Our LP-FT is 3.8 points below the published worst-region number. Both FT and LP-FT used the same fixed recipe, which we didn't tune, and LP-FT is known to be sensitive to learning rate. We think that's the likely cause, but we haven't verified it. Our zero-shot, linear-probe and FT numbers match the published ones within about 1 point, so the pipeline itself is sound."

**"How do you know you didn't cheat on the test set?"**
"Alpha and the linear-probe weight decay were picked only on ID validation. The OOD-val choice is shown separately and labelled. The test splits were only ever used for final reporting."

**"Are the differences significant?"**
"OOD accuracy varies only 0.1–0.3 points across seeds, so the 1–1.4 point gaps there are real. Worst-region varies about 1 point across seeds, so worst-region gaps under about 2 points are within noise."

**"How did you check your code was right?"**
"Four ways.
- Zero-shot lands at the expected ~20%.
- WiSE at alpha 0 and alpha 1 reproduces the endpoint models' predictions 100%.
- Our metrics match the official WILDS evaluator to within 3 × 10⁻⁸.
- The split sizes match the official ones exactly."

**"Couldn't Africa just be harder images?"**
"Partly, maybe. But if African houses were classified as well as houses elsewhere, Africa accuracy would rise from about 37.5% to about 46%. And four confusions alone make up about a third of all Africa errors. That points strongly to the label prior."

**"What would you do next?"**
"Re-weight or re-balance the training labels by region, sweep the learning rate for LP-FT, and check whether DINOv2's linear probe shows the same Africa shortcut."
