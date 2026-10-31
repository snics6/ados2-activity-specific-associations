# 事前指定の設計（凍結）— 話者判定に依存しない版

凍結日時: 2026-10-16T00:33:35+09:00　設計ハッシュ: `7ff704f8fab270b5`

この設計は `outputs2/design_initiator_frozen.json (protocol_initiator6)` を置き換える。以下の5セル・符号・族分けは、結果を見た後に変更しない。

## なぜ置き換えたか

課題3の話者判定を人手で検証した結果（outputs2/speech_audit）を受けて、話者ラベルに依存する特徴をすべて外した。課題3の2セルは新設、課題6は子の発話数から沈黙の割合へ、課題7は連鎖の平均長から沈黙の割合へ、課題4は据え置き。

人手検証の結果: 課題3・55人・1673発話。発話単位の一致 53.6%（全て検査者と答える基準値 80.1% を下回る）、時間重み 61.9%、子の適合率 24.6%、子の再現率 64.6%、誰も話していないのに書き起こされた行 6.2%。連鎖の平均長は自動 ρ=+0.369 に対し人手 ρ=-0.074（同じ52人）。

## 対象の5セル（すべて検定する）

| 課題 | 特徴 | 予想する向き | 有効n | 通過に必要な \|ρ\| |
|---|---|---|---|---|
| 3 共同注意 | 呼びかけ語の数（1分あたり）<br>`txt_attention_bid_per_min` | ＋（大きいほどスコアが高い） | 54 | 0.316 |
| 3 共同注意 | 呼びかけ直後の頭の振れ<br>`ges_child_head_turn_z` | −（大きいほどスコアが低い） | 37 | 0.381 |
| 6 本のストーリーの説明 | 沈黙の割合<br>`dyad_silence_frac_all` | ＋（大きいほどスコアが高い） | 59 | 0.302 |
| 7 自由遊び | 沈黙の割合<br>`dyad_silence_frac_all` | ＋（大きいほどスコアが高い） | 58 | 0.305 |
| 4 実演 | 子の体を引く（胴体が20度以上傾いたフレーム/分）<br>`ges_child_leaning_away_per_min` | ＋（大きいほどスコアが高い） | 52 | 0.322 |

## 各セルが何に依存するか

| 特徴 | 話者ラベル | 書き起こしの文字 |
|---|---|---|
| `txt_attention_bid_per_min` | **不要** | 必要 |
| `ges_child_head_turn_z` | **不要** | 不要 |
| `dyad_silence_frac_all` | **不要** | 不要 |
| `ges_child_leaning_away_per_min` | **不要** | 不要 |

自動が第三者（`other`）とした区間について: 自動が other とした区間は、課題3では95.0%（133/140）が実際には検査者か子の発話であった。課題6・7についても人手で目視確認し、第三者の発話は無く、8割が検査者・2割が子であることを確かめた。よって沈黙の割合では other も声として数える。

## 向きを決めた理由

- **共同注意 × 呼びかけ語の数（1分あたり） → SA**: 共同注意は大人が仕掛ける課題である。子が応じないほど検査者は呼びかけを重ねる必要があるので、呼びかけ語は多くなる。話者を問わずに語を数えるので、話者判定の誤りが入らない。生の回数ではなく1分あたりにするのは、課題長が課題によってはスコアと結びつくためである（課題6では課題長と SA が ρ=-0.307）。
- **共同注意 × 呼びかけ直後の頭の振れ → SA**: 共同注意の項目が採点しているのは、呼びかけに対して子が対象へ目を向けるかである。SA が高い子ほど向き直る動きが小さい。その子自身が課題中に見せる首の振れ幅で標準化するので、もともとよく動く子が反応ありになることはない。顔追跡と人手の課題区切りだけを使い、書き起こしも話者ラベルも使わない。
- **本のストーリーの説明 × 沈黙の割合 → SA**: 子の自発的発話が明確に問われる課題である。やり取りが乏しいほど声の出ていない時間が長くなり、SA は高い。子と検査者を合併してから割合を取るので、両者の取り違えは値に影響しない。
- **自由遊び × 沈黙の割合 → SA**: 自由遊びでもやり取りが続くほど相互性が保たれており、声の出ていない時間は短い。課題6と同じ向きを予想する。
- **実演 × 子の体を引く（胴体が20度以上傾いたフレーム/分） → SA**: 大人の身体的動作の指示に子が従うかを明確に見る課題。子の身体動作を代表する量であり、指示から身を引く姿勢が多いほど SA は高い。最初の設計から変えていない。姿勢追跡のみで、音声の話者判定を使わない。

## 特徴の定義（凍結）

**呼びかけ語の数（1分あたり）**

- 語: 見て、みて、ほら、ホラ、こっち、ここ見、ここみ、あれ見、そっち、なんだ、何だ、なに?、何?、これ?、なにかな、何かな、うさぎ、ウサギ
- 除外: 直前が「て」「で」の「見て」（「押してみて」等）は呼びかけとみなさない
- 3.0 秒以内に続く呼びかけは1回にまとめる
- 話者による絞り込み: none -- the speaker label is deliberately not used
- 課題区間の合計の長さで割る

**呼びかけ直後の頭の振れ**

- 起点: the start of the first attention bid in the activity (not its end: a child who turns often does so while the examiner is still saying the name, and the baseline window has to sit before the bid)
- 直前 2.0 秒を基準、直後 3.0 秒を観測窓
- 測る量: max |yaw - median(yaw over the baseline)| in the response window, as a z against the same child's swings elsewhere in the activity
- 出どころ: the session timeline (data/<pid>/<pid>_multimodal_session_v1.json), face role=child, 0.25 s sampling, taken over the whole session so the baseline exists when the bid opens the activity; where a frame carries two faces tracked as the child, the higher det_score wins

**沈黙の割合**

- 1 - (union of every detected speech segment) / (total length of the activity's spans); segments the diariser left unattributed are counted as speech

## 手続き

- 主要な検定: one-sided permutation test on Spearman rho, in the frozen direction of each cell（並べ替え 10000 回）
- 多重比較の補正: Benjamini-Hochberg within family, over the tested cells only（SA族 5 本）
- 有意水準: 0.05
- 区間: percentile bootstrap 95% CI on Spearman rho (two-sided, descriptive)（ブートストラップ 10000 回）
- 副次: LOPO with the fold-wise sign, descriptive only, not a second test
- コホート: configs/cohorts/features_63.yaml (n=59)
- 課題区間: data/task_segments.json (manual canonical)

## この設計の位置づけ

- **向きの出どころ**: 向きは各課題が引き出そうとしているものから決めた。課題6の沈黙は、課題7と同じ理屈（やり取りが乏しいほど症状が重い）による。
- **指定した組の出どころ**: 課題3の2セルは、相関を1つも計算する前に、「検査者が対象への注意を呼びかける箇所」と「子がそれに反応する箇所」として名指しされた。ADOS-2 の共同注意項目が採点しているものそのものであり、指定した組も向きもプロトコルから来ていて、データから来ていない。同じ作法は課題6でも守られており、そこでは同じ向きを計算前に宣言して予想が外れ、外れたまま記録している（outputs2/design_swap/cells_other_tasks.csv）。
- **凍結時点で既知だったこと**: ハッシュを記録したのは、5セルの ρ を計算した後である。このラウンドが前ラウンドの監査から始まり、監査そのものが ρ を出す作業だったため。指定した組と向きが事前であることは変わらないが、「ハッシュを相関より先に記録した」とは書けない。課題6・7の沈黙の割合は、話者判定の誤りを受けないという方法上の理由で選ばれたが、選ぶ時点でその ρ は見えていた。課題3の2つの量の運用上の細部（語彙の広さ、起点、1分あたりにするか）は、4通りを比べたうえで決めた。4通りとも5セルすべてが BH を通過する（outputs2/design_swap/cells.csv）ので、この選択が結果を決めてはいない。
- **位置づけ**: **公開の事前登録ではなく、事前に固定した仕様である。**指定した組と向きはプロトコルから決めており、データから決めていない。ただしハッシュの記録は相関の計算より後であり、コホートも前ラウンドと同一である。確認的に主張しきるには、まだ見ていない標本で検定する必要がある。この設計が加えるのは、セルが測定済みの誤りに乗っていないことの保証である。

