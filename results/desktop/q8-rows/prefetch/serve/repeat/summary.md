# Repeating the Q8_0 loop comparison

[Protocol](README.md) · [Statistics](counts.json) · [First comparison](../summary.md) · [Repack repeat](repack.json.gz) · [Mapped repeat](mapped.json.gz)

The first comparison ran mapped followed by repack. The repeat ran repack followed by mapped. All four settings used the same decoder family. No server reported a repacked buffer. The score and token traces agreed across all 16 diagnostics. Every timed output matched its untimed reference.

| Loop | Meets the repeat rule |
| --- | --- |
| unroll | No |
| t0_8 | No |
| t1_16 | No |

Ratios above one favor the right loop. Each pair includes both questions. The order columns split the pairs according to which loop ran earlier in the round. Overall divides the sums of the original durations.

## Combined

| Interval | Left | Right | Median ratio | Right wins | Left first | Right first | Overall |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Generation | plain | unroll | 0.9946× | 14/32 | 0.9946× | 0.9936× | 0.9983× |
| Generation | plain | t0_8 | 1.0233× | 20/32 | 1.0264× | 1.0085× | 0.9910× |
| Generation | plain | t1_16 | 1.0303× | 19/32 | 1.0684× | 1.0079× | 1.0364× |
| Generation | unroll | t0_8 | 1.0072× | 17/32 | 1.0072× | 1.0109× | 0.9927× |
| Generation | unroll | t1_16 | 1.0313× | 18/32 | 1.0548× | 0.9973× | 1.0382× |
| Generation | t0_8 | t1_16 | 1.0461× | 20/32 | 1.1177× | 1.0372× | 1.0458× |
| Request | plain | unroll | 1.0056× | 17/32 | 1.0056× | 1.0063× | 1.0102× |
| Request | plain | t0_8 | 1.0307× | 19/32 | 1.0434× | 1.0012× | 0.9944× |
| Request | plain | t1_16 | 1.0356× | 19/32 | 1.0609× | 1.0149× | 1.0360× |
| Request | unroll | t0_8 | 0.9824× | 15/32 | 0.9794× | 0.9955× | 0.9843× |
| Request | unroll | t1_16 | 1.0075× | 17/32 | 1.0222× | 0.9870× | 1.0256× |
| Request | t0_8 | t1_16 | 1.0430× | 20/32 | 1.0769× | 1.0301× | 1.0419× |
| First token | plain | unroll | 1.0389× | 23/32 | 1.0442× | 1.0226× | 1.0430× |
| First token | plain | t0_8 | 1.0092× | 16/32 | 1.0468× | 0.9718× | 1.0037× |
| First token | plain | t1_16 | 1.0215× | 21/32 | 1.0292× | 1.0082× | 1.0358× |
| First token | unroll | t0_8 | 0.9656× | 11/32 | 0.9309× | 0.9779× | 0.9623× |
| First token | unroll | t1_16 | 0.9883× | 14/32 | 0.9933× | 0.9855× | 0.9931× |
| First token | t0_8 | t1_16 | 1.0409× | 17/32 | 1.0461× | 1.0186× | 1.0320× |

## Repeat

| Interval | Left | Right | Median ratio | Right wins | Left first | Right first | Overall |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Generation | plain | unroll | 0.9946× | 7/16 | 0.9877× | 1.0508× | 1.0015× |
| Generation | plain | t0_8 | 0.9914× | 8/16 | 0.9914× | 0.9835× | 0.9693× |
| Generation | plain | t1_16 | 1.0079× | 9/16 | 0.9929× | 1.0079× | 1.0226× |
| Generation | unroll | t0_8 | 0.9710× | 6/16 | 0.9664× | 1.0109× | 0.9679× |
| Generation | unroll | t1_16 | 1.0378× | 9/16 | 1.0516× | 1.0221× | 1.0210× |
| Generation | t0_8 | t1_16 | 1.0461× | 10/16 | 1.0832× | 1.0461× | 1.0549× |
| Request | plain | unroll | 1.0056× | 9/16 | 0.9882× | 1.0337× | 1.0053× |
| Request | plain | t0_8 | 0.9683× | 6/16 | 0.9683× | 0.9694× | 0.9632× |
| Request | plain | t1_16 | 1.0149× | 9/16 | 1.0129× | 1.0149× | 1.0160× |
| Request | unroll | t0_8 | 0.9602× | 5/16 | 0.9506× | 0.9869× | 0.9582× |
| Request | unroll | t1_16 | 1.0222× | 9/16 | 1.0222× | 1.0121× | 1.0107× |
| Request | t0_8 | t1_16 | 1.0397× | 10/16 | 1.0769× | 1.0088× | 1.0548× |
| First token | plain | unroll | 1.0277× | 11/16 | 1.0277× | 1.0216× | 1.0158× |
| First token | plain | t0_8 | 0.9698× | 5/16 | 1.0051× | 0.9494× | 0.9478× |
| First token | plain | t1_16 | 1.0028× | 8/16 | 1.0474× | 0.9657× | 0.9995× |
| First token | unroll | t0_8 | 0.9299× | 3/16 | 0.8917× | 0.9428× | 0.9331× |
| First token | unroll | t1_16 | 1.0009× | 8/16 | 1.0111× | 0.9829× | 0.9840× |
| First token | t0_8 | t1_16 | 1.0625× | 10/16 | 1.0696× | 1.0146× | 1.0545× |

## Initial

| Interval | Left | Right | Median ratio | Right wins | Left first | Right first | Overall |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Generation | plain | unroll | 0.9916× | 7/16 | 1.0208× | 0.9480× | 0.9955× |
| Generation | plain | t0_8 | 1.0392× | 12/16 | 1.0534× | 1.0104× | 1.0110× |
| Generation | plain | t1_16 | 1.0852× | 10/16 | 1.0964× | 1.0226× | 1.0490× |
| Generation | unroll | t0_8 | 1.0267× | 11/16 | 1.0267× | 1.0217× | 1.0156× |
| Generation | unroll | t1_16 | 1.0313× | 9/16 | 1.0548× | 0.9973× | 1.0537× |
| Generation | t0_8 | t1_16 | 1.0435× | 10/16 | 1.1444× | 1.0245× | 1.0376× |
| Request | plain | unroll | 1.0025× | 8/16 | 1.0288× | 0.9715× | 1.0146× |
| Request | plain | t0_8 | 1.0467× | 13/16 | 1.0482× | 1.0209× | 1.0234× |
| Request | plain | t1_16 | 1.0740× | 10/16 | 1.0796× | 1.0228× | 1.0543× |
| Request | unroll | t0_8 | 1.0265× | 10/16 | 1.0265× | 1.0144× | 1.0087× |
| Request | unroll | t1_16 | 0.9965× | 8/16 | 1.0546× | 0.9870× | 1.0392× |
| Request | t0_8 | t1_16 | 1.0430× | 10/16 | 1.0881× | 1.0354× | 1.0302× |
| First token | plain | unroll | 1.0447× | 12/16 | 1.0737× | 1.0226× | 1.0674× |
| First token | plain | t0_8 | 1.0495× | 11/16 | 1.1067× | 1.0288× | 1.0570× |
| First token | plain | t1_16 | 1.0215× | 13/16 | 1.0252× | 1.0168× | 1.0690× |
| First token | unroll | t0_8 | 1.0007× | 8/16 | 1.0102× | 0.9969× | 0.9902× |
| First token | unroll | t1_16 | 0.9780× | 6/16 | 0.9624× | 0.9857× | 1.0015× |
| First token | t0_8 | t1_16 | 0.9939× | 7/16 | 0.9921× | 1.0186× | 1.0114× |

## Mapped initial

| Interval | Left | Right | Median ratio | Right wins | Left first | Right first | Overall |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Generation | plain | unroll | 0.9501× | 3/8 | 1.0174× | 0.8992× | 0.9697× |
| Generation | plain | t0_8 | 1.0252× | 5/8 | 1.0859× | 0.9046× | 0.9800× |
| Generation | plain | t1_16 | 0.9773× | 3/8 | 1.0399× | 0.9560× | 1.0083× |
| Generation | unroll | t0_8 | 1.0335× | 5/8 | 1.0335× | 0.9910× | 1.0106× |
| Generation | unroll | t1_16 | 0.9865× | 3/8 | 1.0243× | 0.9812× | 1.0398× |
| Generation | t0_8 | t1_16 | 0.9922× | 4/8 | 1.0695× | 0.9729× | 1.0288× |
| Request | plain | unroll | 0.9730× | 3/8 | 1.0190× | 0.9466× | 1.0010× |
| Request | plain | t0_8 | 1.0392× | 6/8 | 1.0908× | 0.9289× | 0.9998× |
| Request | plain | t1_16 | 0.9840× | 3/8 | 1.0352× | 0.9670× | 1.0177× |
| Request | unroll | t0_8 | 1.0114× | 4/8 | 1.0322× | 0.9979× | 0.9988× |
| Request | unroll | t1_16 | 0.9825× | 3/8 | 0.9822× | 0.9825× | 1.0168× |
| Request | t0_8 | t1_16 | 0.9983× | 4/8 | 1.0591× | 0.9841× | 1.0180× |
| First token | plain | unroll | 1.0656× | 6/8 | 1.0787× | 1.0452× | 1.0897× |
| First token | plain | t0_8 | 1.0642× | 5/8 | 1.1227× | 1.0007× | 1.0537× |
| First token | plain | t1_16 | 1.0215× | 7/8 | 1.0252× | 1.0124× | 1.0431× |
| First token | unroll | t0_8 | 0.9548× | 2/8 | 0.9080× | 0.9871× | 0.9669× |
| First token | unroll | t1_16 | 0.9748× | 1/8 | 0.9136× | 0.9857× | 0.9572× |
| First token | t0_8 | t1_16 | 0.9876× | 3/8 | 1.0221× | 0.9876× | 0.9900× |

## Repack initial

| Interval | Left | Right | Median ratio | Right wins | Left first | Right first | Overall |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Generation | plain | unroll | 1.0208× | 4/8 | 1.0208× | 1.0146× | 1.0214× |
| Generation | plain | t0_8 | 1.0526× | 7/8 | 1.0332× | 1.0645× | 1.0424× |
| Generation | plain | t1_16 | 1.1107× | 7/8 | 1.1030× | 1.2212× | 1.0910× |
| Generation | unroll | t0_8 | 1.0267× | 6/8 | 1.0267× | 1.0312× | 1.0206× |
| Generation | unroll | t1_16 | 1.0813× | 6/8 | 1.0813× | 1.0864× | 1.0681× |
| Generation | t0_8 | t1_16 | 1.1033× | 6/8 | 1.1444× | 1.0574× | 1.0466× |
| Request | plain | unroll | 1.0288× | 5/8 | 1.0288× | 1.0155× | 1.0281× |
| Request | plain | t0_8 | 1.0482× | 7/8 | 1.0482× | 1.0613× | 1.0474× |
| Request | plain | t1_16 | 1.1445× | 7/8 | 1.1195× | 1.1744× | 1.0922× |
| Request | unroll | t0_8 | 1.0265× | 6/8 | 1.0265× | 1.0165× | 1.0188× |
| Request | unroll | t1_16 | 1.1218× | 5/8 | 1.1218× | 1.0820× | 1.0624× |
| Request | t0_8 | t1_16 | 1.0993× | 6/8 | 1.0881× | 1.0993× | 1.0428× |
| First token | plain | unroll | 1.0392× | 6/8 | 1.0699× | 1.0194× | 1.0460× |
| First token | plain | t0_8 | 1.0495× | 6/8 | 1.0835× | 1.0373× | 1.0603× |
| First token | plain | t1_16 | 1.0655× | 6/8 | 1.1508× | 1.0616× | 1.0962× |
| First token | unroll | t0_8 | 1.0219× | 6/8 | 1.0263× | 1.0125× | 1.0137× |
| First token | unroll | t1_16 | 1.0465× | 5/8 | 1.0511× | 0.9999× | 1.0480× |
| First token | t0_8 | t1_16 | 1.0410× | 4/8 | 0.9532× | 1.1542× | 1.0339× |

## Repack repeat

| Interval | Left | Right | Median ratio | Right wins | Left first | Right first | Overall |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Generation | plain | unroll | 0.9946× | 3/8 | 0.9946× | 0.9812× | 0.9807× |
| Generation | plain | t0_8 | 1.0202× | 5/8 | 1.0233× | 0.9138× | 0.9608× |
| Generation | plain | t1_16 | 0.9830× | 3/8 | 0.9518× | 1.0013× | 0.9998× |
| Generation | unroll | t0_8 | 0.9916× | 4/8 | 0.9470× | 1.0735× | 0.9797× |
| Generation | unroll | t1_16 | 1.0221× | 4/8 | 1.0040× | 1.0221× | 1.0195× |
| Generation | t0_8 | t1_16 | 1.0048× | 4/8 | 1.1012× | 0.9948× | 1.0406× |
| Request | plain | unroll | 1.0056× | 5/8 | 1.0056× | 0.9917× | 0.9892× |
| Request | plain | t0_8 | 0.9895× | 4/8 | 1.0007× | 0.9272× | 0.9525× |
| Request | plain | t1_16 | 0.9777× | 3/8 | 0.9372× | 1.0028× | 0.9823× |
| Request | unroll | t0_8 | 0.9602× | 3/8 | 0.9354× | 1.0410× | 0.9629× |
| Request | unroll | t1_16 | 1.0121× | 4/8 | 0.9844× | 1.0121× | 0.9930× |
| Request | t0_8 | t1_16 | 0.9812× | 3/8 | 1.0835× | 0.9594× | 1.0313× |
| First token | plain | unroll | 1.0238× | 6/8 | 1.0238× | 1.0224× | 1.0142× |
| First token | plain | t0_8 | 0.9698× | 2/8 | 1.0045× | 0.9668× | 0.9314× |
| First token | plain | t1_16 | 0.9657× | 2/8 | 0.9188× | 0.9657× | 0.9375× |
| First token | unroll | t0_8 | 0.9299× | 1/8 | 0.8559× | 0.9527× | 0.9183× |
| First token | unroll | t1_16 | 0.9629× | 2/8 | 0.9249× | 0.9629× | 0.9244× |
| First token | t0_8 | t1_16 | 0.9607× | 3/8 | 1.0379× | 0.9055× | 1.0066× |

## Mapped repeat

| Interval | Left | Right | Median ratio | Right wins | Left first | Right first | Overall |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Generation | plain | unroll | 1.0325× | 4/8 | 0.9443× | 1.0908× | 1.0234× |
| Generation | plain | t0_8 | 0.9669× | 3/8 | 0.9669× | 0.9947× | 0.9781× |
| Generation | plain | t1_16 | 1.0536× | 6/8 | 1.0607× | 1.0504× | 1.0467× |
| Generation | unroll | t0_8 | 0.9664× | 2/8 | 0.9664× | 0.9350× | 0.9557× |
| Generation | unroll | t1_16 | 1.0516× | 5/8 | 1.0516× | 1.0570× | 1.0227× |
| Generation | t0_8 | t1_16 | 1.0466× | 6/8 | 1.0832× | 1.0466× | 1.0701× |
| Request | plain | unroll | 1.0066× | 4/8 | 0.9689× | 1.0808× | 1.0216× |
| Request | plain | t0_8 | 0.9603× | 2/8 | 0.9603× | 0.9694× | 0.9740× |
| Request | plain | t1_16 | 1.0527× | 6/8 | 1.0741× | 1.0383× | 1.0516× |
| Request | unroll | t0_8 | 0.9534× | 2/8 | 0.9635× | 0.9341× | 0.9534× |
| Request | unroll | t1_16 | 1.0222× | 5/8 | 1.0222× | 1.0599× | 1.0293× |
| Request | t0_8 | t1_16 | 1.0548× | 7/8 | 1.0769× | 1.0397× | 1.0796× |
| First token | plain | unroll | 1.0306× | 5/8 | 1.0343× | 0.9962× | 1.0173× |
| First token | plain | t0_8 | 0.9530× | 3/8 | 1.0175× | 0.9004× | 0.9634× |
| First token | plain | t1_16 | 1.0732× | 6/8 | 1.0989× | 1.0026× | 1.0640× |
| First token | unroll | t0_8 | 0.9333× | 2/8 | 0.9574× | 0.9333× | 0.9470× |
| First token | unroll | t1_16 | 1.0363× | 6/8 | 1.0228× | 1.0646× | 1.0459× |
| First token | t0_8 | t1_16 | 1.0745× | 7/8 | 1.0812× | 1.0743× | 1.1044× |
