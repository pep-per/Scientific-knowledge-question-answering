# Conf Gate Manual Judgment

정답 라벨 없이 query와 top3 문서 내용을 직접 비교한 주관적 적합성 판정입니다. MAP 실제 결과와 다를 수 있지만, 제출 전 sanity check 용도로 사용합니다.

## Summary

| variant | best가 더 적절 | gate가 더 적절 | 비슷/판단 어려움 | changed rows |
| --- | ---: | ---: | ---: | ---: |
| m002 | 13 | 4 | 1 | 18 |
| m005 | 5 | 2 | 0 | 7 |
| m008 | 3 | 2 | 0 | 5 |

## Row Judgment

| eval_id | winner | variants | reason |
| ---: | --- | --- | --- |
| 38 | best | m002 | m002 third is SMS trojan malware; best third is at least Jupiter-related. |
| 39 | best | m002 | best third is antibiotic-related; m002 third is fertilizer baseline recording, less direct. |
| 40 | tie | m002 | both third docs are weak for Venus brightness; no clear manual winner. |
| 69 | best | m002,m005 | best includes BMI limitation/general measurement; gate adds vegetarian BMI difference. |
| 201 | best | m002,m005,m008 | same set but best rank2 more directly explains sunrise via rotation/revolution. |
| 214 | gate | m002 | gate puts atom nucleus/electron-orbit overview before a narrower electron description. |
| 221 | best | m002 | gate adds a document saying parallel bulbs increase current, conflicting with the query wording. |
| 230 | best | m002,m005,m008 | best rank2 directly explains wind via density/energy transfer; gate promotes erosion-by-wind. |
| 231 | best | m002 | best rank2 explains sea evaporation scale; gate rank2 estuary-highest-rate is less about cause. |
| 233 | gate | m002 | gate promotes emotional support over a sexual physiology document for relationship emotion query. |
| 238 | best | m002,m005,m008 | best rank2 power/resistance relation is more useful than generic wire/battery component doc. |
| 256 | best | m002 | best third is BMI category/overweight; gate third is normal growth BMI and less about limitations. |
| 264 | best | m002,m005 | best keeps physiological sexual response/lubrication before unrelated learning-theory term. |
| 267 | best | m002 | both third docs are weak, but air composition is less off-topic than sound speed in air. |
| 268 | best | m002 | best rank2 directly says droplets collide/grow; gate promotes rainbow before precipitation mechanism. |
| 273 | gate | m002,m005,m008 | gate third broadly summarizes ocean effects on coastal climate; best third is narrower continental-interior contrast. |
| 303 | best | m002 | best ranks camouflage before deceptive pattern for color-based survival query. |
| 304 | gate | m002,m005,m008 | gate ranks fatigue/ATP supply effect before ATP-storage-duration detail for high-intensity exercise effects. |
