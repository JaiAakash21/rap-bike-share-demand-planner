# How the planner explains a forecast

The operator asks two questions. How busy is this hour usually, and what changed for this particular day? For each date, the planner takes up to eight earlier non-holiday occurrences of the same weekday. It runs the selected model on each earlier rental-history bundle while keeping the forecast's hour, weekday and month fixed. The average of those predictions is the usual-day reference. Reference dates are visible in the app.

## Where the numbers come from

For each hour, the model runs with four input combinations. A uses the ordinary-day calendar and comparable histories. B uses the scheduled holiday status and those same histories. C uses an ordinary-day calendar and the current rental history. D uses the scheduled calendar and current history. D is the issued forecast. Every prediction uses only rental observations available by the relevant issue time.

The holiday contribution averages the changes from A to B and from C to D. The history contribution averages the changes from A to C and from B to D. This shares the interaction between those two groups. The contributions add up to D minus A at each hour. Summing them gives the day-level difference. The peak explanations also report each hour's rank on the usual profile, so an operator can see why an hour remains busy even when its forecast falls below normal.

The weekly baseline identifies the precise historical count it copied. If last week's record is absent, it uses the median of available same-hour observations from the prior four weeks, then the historical median for that clock hour. Its holiday adjustment is zero. A model switch rebuilds the display from that model's saved outputs.

## A check an operator can repeat

For Christmas, boosting predicts **2,576** rentals. Holding history fixed and changing only the calendar to an ordinary working day gives **3,974**. This rerun differs from the averaged holiday contribution of about **1,078 fewer** because the average also evaluates the holiday using comparable histories. The app names the changed input and shows both predictions.

During verification, the program alters future rental counts and future recorded weather and repeats the day forecast and explanations, including on Christmas. The issued values and reasons must match the saved results. It also checks the attribution arithmetic and verifies the three peak hours against the actual model output.

## Limits in a dispatch decision

The quantities describe a fitted model's response. Observational data cannot establish what the holiday caused. The training window contains only eleven holiday dates for boosting. On Christmas its highest predicted hour was 08:00 and the highest observed hour was 14:00. A missing early-morning actual limits what can be said about that day's true peak. Realized weather, station inventory and attempted trips at empty stations are absent from the historical forecast. The operator can use the live inventory view to check current shortages before dispatch.
