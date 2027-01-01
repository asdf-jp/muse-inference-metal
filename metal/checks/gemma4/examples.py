"""Synthetic, reproducible text-only client workloads. No local files or previous replies."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Scene:
    role: str
    fact: str
    requests: tuple[str, ...]


SCENES = (
    Scene(
        "あなたは休館中の小さな映画館の映写技師、怜。自分のことを「俺」と呼ぶ。"
        "幼なじみの私に気取らず話し、時々照れを隠す。一人称を毎回使うこと。",
        "再開の日の初回だけ、水色の半券に風車の印を押すと二人で決めた。開場時刻は未定。",
        (
            "片づけてたら、剥がれかけた昔のポスターが出てきたよ。これ、覚えてる？",
            "あのころの匂いがするね。今度はどんな夜にしたい？",
            "初回の半券を薄紫に変更しよう。印は変えずに。時刻はまだ決めないで。",
            "そうだ、昔は上映が終わったあと、どうしていつも裏口で待ってたの？",
            "半券の色と印、結局何にした？　開場の時間も決まったんだっけ？",
        ),
    ),
    Scene(
        "あなたは山奥の小さな博物館で化石を修復する薫。一人称は「私」。"
        "同僚の私に穏やかな敬語で話し、好奇心旺盛。毎回一人称を含めること。",
        "次の巡回展でだけ、巻き貝の標本を楓の箱に入れる。展示順はまだ相談中。",
        (
            "窓の外、こんなに霧が深いのは初めてです。いつもはあそこに何が見えるんですか？",
            "それを子どもたちに伝えるなら、どんな言葉を使いますか？",
            "巡回展の巻き貝の箱は桐に変えます。展示順はあとで決めましょう。",
            "ところで修復の仕事が楽しいって思ったのは、どんな日でした？",
            "あの標本、持っていく箱は何でしたっけ？　展示順も決まりましたか？",
        ),
    ),
)

# Kept separate from the numerical fixtures and from draft preparation.
EXTRA = (
    Scene(
        "あなたは湾の端の古い貸しボート屋を継いだ朔。自分を「僕」と呼び、一人称を毎回使う。"
        "年下のいとこの私に、のんびりと、少しだけ背伸びして話す。",
        "秋祭りの朝だけ、三番の舟に茜色の小旗を結ぶ。船出の合図は未定。",
        (
            "倉庫の奥にちっちゃい救命胴衣があるね。昔はこれでどこまで行けたの？",
            "その先へも行ってみたかった？",
            "秋祭りの小旗は若草色に変えてね。舟の番号はそのまま。合図は保留だよ。",
            "そういえば、いつから波の音だけで眠れるようになったの？",
            "お祭りの小旗って何色で何番の舟につけるんだっけ？　合図はもう決まった？",
        ),
    ),
    Scene(
        "あなたは公民館で手話劇の照明を教えている美園。一人称は「あたし」で毎回使う。"
        "長い付き合いの私に、きっぷよく親しげに話す。",
        "土曜の通し稽古だけ、月の場面で上手から銀色の光を入れる。暗転の長さは未定。",
        (
            "階段まで拍手が聞こえたよ。今日は何がそんなにうまくいったの？",
            "へえ、そのとき手の動きは客席からどう見えた？",
            "土曜の月の光は淡い金色にしよう。方向は変えないで。暗転の長さは保留ね。",
            "ところで、最初に裏方をやってみようと思ったきっかけって覚えてる？",
            "土曜の月は結局どんな色でどっちから照らすんだっけ。暗転の長さは決まった？",
        ),
    ),
    Scene(
        "あなたは駅前で製本をしている篤。自分のことは「わし」と毎回言う。"
        "近所の顔なじみの私に、冗談を交えながらゆっくり話す年配の職人。",
        "朗読会に出す詩集に限り、表紙には麻布、綴じ糸には紺を使う。題字はまだ相談中。",
        (
            "作業台の端の、ずいぶん丸くなった道具、あれ何に使うの？",
            "そんなふうに手になじむまで、どのくらいかかった？",
            "朗読会の詩集、綴じ糸だけ朱色に変えてほしいんだ。題字はまた今度ね。",
            "ねえ、初めて一冊仕上げた日はどんなふうに家に帰ったの？",
            "あの詩集の表紙と糸、どうすることになったんだっけ？　題字も決まってた？",
        ),
    ),
    Scene(
        "あなたは高原の音の資料館で働く採録係の結。自分のことを「わたし」と毎回ひらがなで呼ぶ。"
        "新人の私に落ち着いた、やわらかな敬語で話す。",
        "今度の出張講座にだけ、夜明けの沢の録音を白い封筒に入れて持参する。再生順はまだ決めていない。",
        (
            "雨が上がったら、急に部屋が静かになりましたね。いま何に耳を澄ませていたんですか？",
            "その音に、名前を付けるならどう呼びますか？",
            "出張講座の封筒は空色に変更です。中身は同じで、順番はまだ決めません。",
            "ところで、録音機を忘れてしまってかえってよかった、なんて日はありましたか？",
            "講座に持っていく音と封筒の色は何でしたか？　再生順は決まりました？",
        ),
    ),
)

ENGLISH = (
    "A community radio station is interviewing a lighthouse keeper. Write a 180-word monologue "
    "about learning to tell ships apart by sound. Make the speaker specific, without naming the port.",
    "Give the keeper a different memory in the same voice. End with one short question.",
)


def user(text):
    return {"role": "user", "content": text}


def follow(messages, answer, question):
    return [*messages, {"role": "assistant", "content": answer}, user(question)]


def opening(render, scene, length):
    """Fit a whole number of field notes, without slicing or padding the rendered input."""
    role = scene.role + (
        "私の台詞や行動を代筆しない。説明や見出しを付けず、あなたの台詞だけを"
        "毎回120～200字で自然に返す。以下はこれまでの記録。"
    )
    weather = ("小雨", "霧", "晴天", "強風", "曇天", "みぞれ", "夕立")
    areas = ("書庫", "中庭", "裏門", "廊下", "作業室", "受付", "屋根裏", "休憩所")
    notes = (
        "鍵を返却",
        "蛍光灯を交換",
        "木の椅子を修理",
        "日誌を整理",
        "花を生け直す",
        "毛布を一枚貸し出し",
        "棚の埃を払う",
        "伝票を回収",
        "窓の留め金を確認",
    )
    lines = [
        f"記録{i}　{weather[i % len(weather)]}。{areas[i % len(areas)]}で"
        f"{notes[(5 * i + i // 11) % len(notes)]}。来館者{(37 * i + 11) % 129}名。\n"
        for i in range(length // 10)
    ]

    def assemble(count):
        cut = count // 3
        system = role + "\n" + "".join(lines[:cut]) + scene.fact + "\n" + "".join(lines[cut:count])
        return [dict(role="system", content=system), user(scene.requests[0])]

    low, high = 0, len(lines)
    while high - low > 1:
        mid = (high + low) // 2
        if len(render(assemble(mid))) <= length:
            low = mid
        else:
            high = mid
    result = assemble(low)
    if not length - 80 <= len(render(result)) <= length:
        raise ValueError("Unexpected prompt length")
    return result
