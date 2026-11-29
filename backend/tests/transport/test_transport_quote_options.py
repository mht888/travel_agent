from decimal import Decimal

from backend.services.transport.transport_quote_options import flight_options, train_options


def test_train_options_sort_and_limit_distinct_itineraries():
    transfer = "10:00\n深圳北\n全程8时32分\n长沙南\n停30分\n18:32\n北京西\n¥\n1191.5\n高铁中转"
    body = "\n".join([
        "火车\n¥100起\n高铁动车\n只看直达",
        "06:30\n始\n福田\nG1026\n17:58\n终\n北京西\n¥\n960",
        "07:55\n深圳北\nG302\n16:27\n北京西\n¥\n1107.5",
        "07:55\n深圳北\nG302\n16:27\n北京西\n¥\n1107.5\n全程直达有票，换座一次即可",
        "09:46\n始\n深圳东\nZ182\n08:46\n北京丰台\n+1\n¥\n254.5"
        "\n全程不用下车，车内换座一次即可，票价¥277.5",
        transfer,
        "11:10\n深圳东\nV106\n15:37\n北京丰台\n+1\n¥254.5起",
        "11:41\n深圳北\nG382\n19:30\n北京西\n¥1107.5",
    ])

    options = train_options(body)

    assert [option.amount for option in options] == [Decimal("254.5"), Decimal("277.5"), Decimal("960"), Decimal("1107.5")]
    assert [option.price_type for option in options[:2]] == ["from", "seat_change"]
    assert "次日 15:37" in options[0].label
    assert [option.label.split()[0] for option in options] == ["V106", "Z182", "G1026", "G302"]
    assert train_options("火车\n¥100起") == []
    assert "经长沙南中转" in train_options(transfer)[0].label


def test_flight_options_rank_comparable_prices_and_drop_ambiguous_excerpts():
    options = flight_options([
        "国泰 CX123 09:00–12:00 HK$2,100",
        "南航 CZ3333 08:00–11:00 HKD 890 起",
        "南航 CZ3333 08:00–11:00 HKD 890 起",
        "川航 3U6702 08:30–11:30 1,050港元",
        "深航 ZH9401 09:30–12:30 HK$960",
        "海航 HU7713 11:00–14:00 HK$980",
        "其他航线 USD 599",
        "机票加行李 HK$600 和 HK$99",
    ])

    assert [option.amount for option in options] == [890, 960, 980, 1050]
    assert [option.currency for option in options] == ["HKD"] * 4
    assert options[0].label.startswith("南航 CZ3333") and options[0].price_type == "from"
    assert flight_options(["HK$100", "机票 $120"]) == []
