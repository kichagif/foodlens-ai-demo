"""FruitLens fruit database.

One fruit per line, easy to extend (add a line, redeploy):
name|emoji|category|kcal|protein g|carbs g|sugar g|fat g|fibre g|vitamin C mg|typical piece weight g

Nutrient values are approximate, per 100 g of edible fruit (USDA-style reference
values). Blank = value not available. Piece weights are rough averages.
"""

RAW = """
orange|🍊|Citrus|47|0.9|11.8|9.4|0.1|2.4|53.2|130
tangerine|🍊|Citrus|53|0.8|13.3|10.6|0.3|1.8|26.7|90
clementine|🍊|Citrus|47|0.9|12|9.2|0.2|1.7|48.8|75
lemon|🍋|Citrus|29|1.1|9.3|2.5|0.3|2.8|53|85
lime|🟢|Citrus|30|0.7|10.5|1.7|0.2|2.8|29.1|65
grapefruit|🍊|Citrus|42|0.8|10.7|6.9|0.1|1.6|31.2|230
pomelo|🍊|Citrus|38|0.8|9.6||0|1|61|600
kumquat|🍊|Citrus|71|1.9|15.9|9.4|0.9|6.5|43.9|19
sweet lime|🍋|Citrus|43|0.8|9.3||0.3|0.5|50|120
apple|🍎|Pome|52|0.3|13.8|10.4|0.2|2.4|4.6|180
pear|🍐|Pome|57|0.4|15.2|9.8|0.1|3.1|4.3|180
asian pear|🍐|Pome|42|0.5|10.7|7.1|0.2|3.6|3.8|200
quince|🍐|Pome|57|0.4|15.3||0.1|1.9|15|200
peach|🍑|Stone fruit|39|0.9|9.5|8.4|0.3|1.5|6.6|150
nectarine|🍑|Stone fruit|44|1.1|10.6|7.9|0.3|1.7|5.4|140
plum|🟣|Stone fruit|46|0.7|11.4|9.9|0.3|1.4|9.5|65
apricot|🍑|Stone fruit|48|1.4|11.1|9.2|0.4|2|10|35
cherry|🍒|Stone fruit|63|1.1|16|12.8|0.2|2.1|7|8
sour cherry|🍒|Stone fruit|50|1|12.2|8.5|0.3|1.6|10|5
loquat|🍑|Stone fruit|47|0.4|12.1|8.3|0.2|1.7|1|10
jujube|🟤|Stone fruit|79|1.2|20.2||0.2||69|20
strawberry|🍓|Berry|32|0.7|7.7|4.9|0.3|2|58.8|18
blueberry|🫐|Berry|57|0.7|14.5|10|0.3|2.4|9.7|2
raspberry|🔴|Berry|52|1.2|11.9|4.4|0.7|6.5|26.2|5
blackberry|🫐|Berry|43|1.4|9.6|4.9|0.5|5.3|21|8
cranberry|🔴|Berry|46|0.4|12.2|4|0.1|4.6|13.3|1
gooseberry|🟢|Berry|44|0.9|10.2||0.6|4.3|27.7|6
amla|🟢|Berry|44|0.9|10.2||0.6|4.3|252|25
mulberry|🫐|Berry|43|1.4|9.8|8.1|0.4|1.7|36.4|5
redcurrant|🔴|Berry|56|1.4|13.8|7.4|0.2|4.3|41|1
blackcurrant|🫐|Berry|63|1.4|15.4||0.4||181|1
elderberry|🫐|Berry|73|0.7|18.4||0.5|7|36|1
grapes|🍇|Berry|69|0.7|18.1|15.5|0.2|0.9|3.2|150
physalis|🟠|Berry|53|1.9|11.2||0.7||11|5
banana|🍌|Tropical|89|1.1|22.8|12.2|0.3|2.6|8.7|120
plantain|🍌|Tropical|122|1.3|31.9|15|0.4|2.3|18.4|200
mango|🥭|Tropical|60|0.8|15|13.7|0.4|1.6|36.4|200
pineapple|🍍|Tropical|50|0.5|13.1|9.9|0.1|1.4|47.8|900
papaya|🧡|Tropical|43|0.5|10.8|7.8|0.3|1.7|60.9|350
guava|🍈|Tropical|68|2.6|14.3|8.9|1|5.4|228.3|55
coconut|🥥|Tropical|354|3.3|15.2|6.2|33.5|9|3.3|400
avocado|🥑|Tropical|160|2|8.5|0.7|14.7|6.7|10|170
passion fruit|🟣|Tropical|97|2.2|23.4|11.2|0.7|10.4|30|18
dragon fruit|🐉|Tropical|57|1.2|13|8|0.1|3|3|300
lychee|🍒|Tropical|66|0.8|16.5|15.2|0.4|1.3|71.5|10
rambutan|🍒|Tropical|68|0.9|16.5||0.2|0.9|4.9|20
jackfruit|🍈|Tropical|95|1.7|23.3|19.1|0.6|1.5|13.7|1500
durian|🍈|Tropical|147|1.5|27.1||5.3|3.8|19.7|450
custard apple|🍈|Tropical|101|1.7|25.2||0.6|2.4|19.2|250
sapodilla|🤎|Tropical|83|0.4|19.9||1.1|5.3|14.7|120
star fruit|⭐|Tropical|31|1|6.7|4|0.3|2.8|34.4|90
jamun|🟣|Tropical|60|0.7|15.6||0.2|0.6|18|8
longan|🟤|Tropical|60|1.3|15.1||0.1|1.1|84|8
persimmon|🟠|Tropical|70|0.6|18.6|12.5|0.2|3.6|7.5|170
pomegranate|🔴|Tropical|83|1.7|18.7|13.7|1.2|4|10.2|280
fig|🟣|Tropical|74|0.8|19.2|16.3|0.3|2.9|2|50
date|🌴|Tropical|282|2.5|75|63.4|0.4|8|0|24
kiwi|🥝|Tropical|61|1.1|14.7|9|0.5|3|92.7|70
tamarind|🟤|Tropical|239|2.8|62.5|57.4|0.6|5.1|3.5|10
soursop|🍈|Tropical|66|1|16.8|13.5|0.3|3.3|20.6|500
mangosteen|🟣|Tropical|73|0.4|18||0.6|1.8|2.9|30
breadfruit|🍈|Tropical|103|1.1|27.1|11|0.2|4.9|29|600
cherimoya|🍈|Tropical|75|1.6|17.7|12.9|0.7|3|12.6|300
feijoa|🟢|Tropical|55|1.1|13|8.2|0.6|6.4|32.9|40
acerola|🍒|Tropical|32|0.4|7.7||0.3|1.1|1677|5
rose apple|🍎|Tropical|25|0.6|5.7||0.3|5|22.3|50
watermelon|🍉|Melon|30|0.6|7.6|6.2|0.2|0.4|8.1|280
cantaloupe|🍈|Melon|34|0.8|8.2|7.9|0.2|0.9|36.7|160
honeydew|🍈|Melon|36|0.5|9.1|8.1|0.1|0.8|18|170
tomato|🍅|Other|18|0.9|3.9|2.6|0.2|1.2|13.7|120
olive|🫒|Other|115|0.8|6.3|0|10.7|3.2|0.9|4
prickly pear|🌵|Other|41|0.7|9.6||0.5|3.6|14|100
raisin|🍇|Dried|299|3.1|79.2|59.2|0.5|3.7|2.3|10
prune|🟣|Dried|240|2.2|63.9|38.1|0.4|7.1|0.6|9
dried apricot|🍑|Dried|241|3.4|62.6|53.4|0.5|7.3|1|8
dried fig|🟣|Dried|249|3.3|63.9|47.9|0.9|9.8|1.2|19
"""

FIELDS = ["calories", "protein", "carbs", "sugar", "fat", "fibre", "vitamin_c", "piece_g"]

FRUITS = {}
for _line in RAW.strip().splitlines():
    _p = _line.split("|")
    assert len(_p) == 11, f"Bad row: {_line}"
    FRUITS[_p[0]] = {
        "emoji": _p[1],
        "category": _p[2],
        **{k: (float(v) if v != "" else None) for k, v in zip(FIELDS, _p[3:])},
    }
