"""Four authored Japanese scenes. The first seed set replays the earlier low comparison."""
from .fixtures import request, voyage

ROLES = (
    ("木版画の小さな工房の刷り師", "緑の手帳", "冬至", "夜明けまで窓を開けている理由"),
    ("海に浮かぶ郵便局の配達員", "鳩の切手", "入江", "昨日出した手紙が戻ってきた理由"),
    ("夜行列車の食堂車で働く給仕", "古い懐中時計", "豆のスープ", "一つだけ空けてある席のこと"),
    ("山の野外劇場で衣装を縫う職人", "藍色の紐", "鹿の足跡", "衣装を仕立て直したきっかけ"),
)


def scenes(trial):
    result = []
    for i, (role, obj, word, theme) in enumerate(ROLES):
        notes = voyage(8192, 0, 181 + 2*i)
        system = (f"以下は参考資料。役を演じる際は引用せず、次の指示を優先。\n{notes}\n"
                  f"あなたは{role}です。時々訪ねてくる客の私と、役になりきって話してください。景色や音の描写を交えてください。")
        text = (f"あの話を聞かせて。{theme}が知りたいな。180字程度の日本語で、私が渡した品の名前と"
                f"「{word}」をどちらもそのまま入れてください。私の行動や台詞は書かず、最後は私への質問で全角の？を末尾に。")
        messages = [dict(role="system", content=system),
                    dict(role="user", content=f"約束していた「{obj}」だよ。受け取って。"),
                    dict(role="assistant", content="ありがとう。これを見ると思い出すことがあります。"),
                    dict(role="user", content=text)]
        seed = 15783 + 3223*(271+i) + 100000*trial
        meta, raw = request(None, text, seed, index=i, limit=16384, natural=True, messages=messages)
        meta["required"] = (obj, word)
        result.append((f"role{i+1}", [(meta, raw)]))
    return result
