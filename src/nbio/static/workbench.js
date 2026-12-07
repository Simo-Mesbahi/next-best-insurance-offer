const $ = id => document.getElementById(id);
const modelLabels = {
  popularity: "Popularity", content: "Content-based", als: "Collaborative ALS", hybrid: "Hybrid",
  popularity_fallback: "Popularity fallback", content_popularity_fallback: "Content + popularity fallback",
};
const exclusions = {
  need_not_declared: "The product is outside the declared needs.",
  product_already_held: "This product is already held.",
  above_monthly_budget: "The monthly price exceeds the budget.",
  declined_recently: "This plan was declined in the last 60 days.",
  shown_recently: "This plan was shown in the last 21 days.",
};
const money = new Intl.NumberFormat("en-IE", { style: "currency", currency: "EUR" });
const integers = new Intl.NumberFormat("en");
const decimals = new Intl.NumberFormat("en", { minimumFractionDigits: 3, maximumFractionDigits: 3 });
const percent = new Intl.NumberFormat("en", { style: "percent", maximumFractionDigits: 1 });
const title = value => value.charAt(0).toUpperCase() + value.slice(1);
const format = (formatter, value) => value === null || value === undefined ? "—" : formatter.format(value);

let profiles = [];
let report;
let activeQuery;

function el(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

async function request(path, data) {
  const response = await fetch(path, {
    ...(data ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(data) } : {}),
    signal: AbortSignal.timeout(8000),
  });
  const result = await response.json();
  if (!response.ok) {
    const message = typeof result.detail === "string" ? result.detail : "Check the profile fields and try again.";
    throw new Error(message);
  }
  return result;
}

function profileMode() {
  const custom = document.querySelector('input[name="profile-mode"]:checked').value === "custom";
  $("sample-controls").hidden = custom;
  $("profile").disabled = custom;
  $("custom-controls").hidden = !custom;
  $("budget").disabled = !custom;
  return custom;
}

function showProfile() {
  const profile = profiles.find(row => row.id === $("profile").value);
  if (!profile) return;
  const summary = $("profile-summary");
  summary.replaceChildren(
    el("p", profile.needs.map(title).join(" · ")),
    el("p", money.format(profile.monthly_budget_cents / 100) + " budget · " + profile.preferred_tier),
    el("p", profile.held_products.length ? "Already held · " + profile.held_products.map(title).join(", ") : "No existing coverage"),
  );
}

function queryFromForm() {
  const query = { k: Number($("limit").value) };
  if ($("model").value) query.model = $("model").value;
  if (profileMode()) {
    const needs = [...$("needs").querySelectorAll(":checked")].map(node => node.value);
    if (!needs.length) throw new Error("Select at least one declared need.");
    query.profile = {
      needs,
      monthly_budget_cents: Math.round(Number($("budget").value) * 100),
      preferred_tier: Number($("tier").value),
      held_products: $("held").value ? [$("held").value] : [],
    };
  } else {
    query.customer_id = $("profile").value;
  }
  return query;
}

function showOffers(data) {
  const badge = $("effective-model");
  badge.hidden = false;
  badge.textContent = modelLabels[data.effective_model];
  $("results-status").textContent = data.offers.length
    ? data.eligible_plans + " eligible plans · one formula per product · " + data.as_of
    : "No plans match this profile, budget and offer history.";
  $("offers").replaceChildren(...data.offers.map(offer => {
    const item = el("li", undefined, "offer");
    const header = el("div", undefined, "offer-top");
    const heading = el("div");
    heading.append(el("p", title(offer.product) + " · " + offer.tier, "offer-kicker"), el("h3", offer.name));
    header.append(heading, el("span", money.format(offer.monthly_cents / 100) + " / mo", "price"));
    const score = el("div", undefined, "score");
    const meter = el("meter");
    meter.min = 0;
    meter.max = 1;
    meter.value = offer.score;
    meter.setAttribute("aria-label", "Ranking score for " + offer.name);
    score.append(el("span", "Ranking score"), el("strong", decimals.format(offer.score)), meter);
    const reasons = el("details");
    const list = el("ul", undefined, "reasons");
    list.append(...offer.reasons.map(reason => el("li", reason)));
    reasons.append(el("summary", "Why this plan"), list);
    item.append(header, score, reasons);
    return item;
  }));
  $("inspector").hidden = false;
  $("explanation").replaceChildren();
}

function showMetrics() {
  const cohort = $("cohort").value;
  const [start, end] = report.windows.test;
  const cases = report.test.popularity[cohort].cases;
  $("benchmark-meta").textContent = integers.format(cases) + " observed acceptances · " + start + " to " + end + " (exclusive)";
  $("metrics-table").replaceChildren(...Object.entries(report.test).map(([name, groups]) => {
    const values = groups[cohort];
    const row = el("tr");
    if (name === report.default_model) row.className = "selected";
    const label = el("th", modelLabels[name] + (name === report.default_model ? " · Default" : ""));
    label.scope = "row";
    row.append(label,
      el("td", format(decimals, values.ndcg_at_k)),
      el("td", format(percent, values.recall_at_k)),
      el("td", format(percent, values.precision_at_k)),
      el("td", format(decimals, values.map_at_k)),
      el("td", format(percent, values.catalogue_coverage)),
      el("td", integers.format(values.eligibility_violations)),
    );
    return row;
  }));
}

document.querySelectorAll('input[name="profile-mode"]').forEach(input => input.addEventListener("change", profileMode));
$("profile").addEventListener("change", showProfile);
$("cohort").addEventListener("change", () => { if (report) showMetrics(); });

$("rank-form").addEventListener("submit", async event => {
  event.preventDefault();
  $("submit-ranking").disabled = true;
  $("effective-model").hidden = true;
  $("inspector").hidden = true;
  $("offers").replaceChildren();
  $("results-status").textContent = "Ranking eligible plans…";
  try {
    const query = queryFromForm();
    const data = await request("/recommend", query);
    activeQuery = query;
    showOffers(data);
  } catch (error) {
    $("results-status").textContent = error.message;
  } finally {
    $("submit-ranking").disabled = false;
  }
});

$("explain-form").addEventListener("submit", async event => {
  event.preventDefault();
  if (!activeQuery) return;
  const button = event.currentTarget.querySelector("button");
  const target = $("explanation");
  button.disabled = true;
  target.textContent = "Inspecting the selected plan…";
  try {
    const result = await request("/explain", { ...activeQuery, plan_id: $("inspect-plan").value });
    const label = { recommended: "Recommended", eligible_alternative: "Eligible alternative", excluded: "Excluded" };
    const explanations = result.offer?.reasons ?? result.reason_codes.map(code => exclusions[code] ?? code);
    const list = el("ul", undefined, "reasons");
    list.append(...explanations.map(reason => el("li", reason)));
    target.replaceChildren(el("strong", result.plan.name + " · " + label[result.status]), list);
  } catch (error) {
    target.textContent = error.message;
  } finally {
    button.disabled = false;
  }
});

try {
  const [examples, aggregate, catalogue] = await Promise.all([
    request("/demo/customers"), request("/evaluation"), request("/catalog"),
  ]);
  profiles = examples;
  report = aggregate;
  for (const profile of profiles) {
    const option = el("option", profile.id + (profile.collaborative_history ? " · Fitted history" : " · Cold start"));
    option.value = profile.id;
    $("profile").append(option);
  }
  for (const plan of catalogue) {
    const option = el("option", plan.name);
    option.value = plan.id;
    $("inspect-plan").append(option);
  }
  if (!profiles.length) document.querySelector('input[value="custom"][name="profile-mode"]').checked = true;
  profileMode();
  showProfile();
  showMetrics();
  $("model").options[0].textContent = "Default · " + modelLabels[report.default_model];
  $("stat-customers").textContent = integers.format(report.synthetic_customers);
  $("stat-plans").textContent = integers.format(report.plans);
  $("stat-ndcg").textContent = format(decimals, report.test[report.default_model].all.ndcg_at_k);
  $("load-status").hidden = true;
  $("submit-ranking").disabled = false;
  $("rank-form").requestSubmit();
} catch (error) {
  $("load-status").classList.add("error");
  $("load-status").textContent = "The workbench could not load its benchmark. " + error.message;
}
