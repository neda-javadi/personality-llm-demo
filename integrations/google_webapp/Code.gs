/** Persian RTL research web app (50-item Big Five draft). No manual setup needed:
 *  the private Sheet is created automatically on first visit. */
const COLLECTION_ENABLED = false; // Technical switch; does not imply scientific validation.
const QUESTIONNAIRE_VERSION = "ipip_bfas_farsi_50_draft_v4";
const MAX_RESPONSES = 3000;

// [text, aspect, reverse]  — 10 items per trait, 5 normal + 5 reverse, 5 per aspect.
const BANK = {
  openness: [
    ["مطالب تازه را به‌سرعت درک می‌کنم.", "Intellect", 0],
    ["در فهم ایده‌های انتزاعی مشکل دارم.", "Intellect", 1],
    ["از زیبایی طبیعت لذت می‌برم.", "Openness", 0],
    ["از شعر خوشم نمی‌آید.", "Openness", 1],
    ["از حل مسائل پیچیده لذت می‌برم.", "Intellect", 0],
    ["از خواندن متن‌های دشوار دوری می‌کنم.", "Intellect", 1],
    ["هنر را مهم می‌دانم.", "Openness", 0],
    ["به‌ندرت در فکرهایم غرق می‌شوم.", "Openness", 1],
    ["زیبایی چیزهایی را می‌بینم که شاید دیگران متوجهشان نشوند.", "Openness", 0],
    ["چیزهای تازه را به‌آهستگی یاد می‌گیرم.", "Intellect", 1]
  ],
  conscientiousness: [
    ["برنامه‌هایم را به اجرا درمی‌آورم.", "Industriousness", 0],
    ["وسایلم را این‌طرف و آن‌طرف رها می‌کنم.", "Orderliness", 1],
    ["کاری را که شروع می‌کنم به پایان می‌رسانم.", "Industriousness", 0],
    ["وقت خود را تلف می‌کنم.", "Industriousness", 1],
    ["نظم و ترتیب را دوست دارم.", "Orderliness", 0],
    ["شروع جدی کار برایم دشوار است.", "Industriousness", 1],
    ["از برنامهٔ زمانی مشخص پیروی می‌کنم.", "Orderliness", 0],
    ["به‌راحتی حواسم پرت می‌شود.", "Industriousness", 1],
    ["دوست دارم همه‌چیز دقیقاً همان‌طور که باید باشد.", "Orderliness", 0],
    ["بی‌نظمی مرا ناراحت نمی‌کند.", "Orderliness", 1]
  ],
  extraversion: [
    ["به‌راحتی با دیگران دوست می‌شوم.", "Enthusiasm", 0],
    ["با دیگران فاصله نگه می‌دارم.", "Enthusiasm", 1],
    ["در کارهای گروهی مسئولیت را بر عهده می‌گیرم.", "Assertiveness", 0],
    ["در تأثیر گذاشتن بر دیگران مهارت چندانی ندارم.", "Assertiveness", 1],
    ["وقتی خوشحال هستم، شادی‌ام را نشان می‌دهم.", "Enthusiasm", 0],
    ["برای شروع کار منتظر می‌مانم دیگران پیش‌قدم شوند.", "Assertiveness", 1],
    ["زیاد می‌خندم.", "Enthusiasm", 0],
    ["آدم چندان پرشور و شوقی نیستم.", "Enthusiasm", 1],
    ["خودم را رهبر خوبی می‌دانم.", "Assertiveness", 0],
    ["نظرهایم را برای خودم نگه می‌دارم.", "Assertiveness", 1]
  ],
  agreeableness: [
    ["احساسات دیگران را درک می‌کنم.", "Compassion", 0],
    ["به مشکلات دیگران علاقه‌ای ندارم.", "Compassion", 1],
    ["به افراد صاحب‌اختیار احترام می‌گذارم.", "Politeness", 0],
    ["فکر می‌کنم از دیگران برترم.", "Politeness", 1],
    ["با احساسات دیگران همدلی می‌کنم.", "Compassion", 0],
    ["به نیازهای دیگران اهمیت نمی‌دهم.", "Compassion", 1],
    ["از تحمیل خواسته‌هایم به دیگران خودداری می‌کنم.", "Politeness", 0],
    ["به دیگران توهین می‌کنم.", "Politeness", 1],
    ["دوست دارم برای دیگران کاری انجام دهم.", "Compassion", 0],
    ["از جر و بحث لذت می‌برم.", "Politeness", 1]
  ],
  neuroticism: [
    ["به‌راحتی عصبانی می‌شوم.", "Volatility", 0],
    ["احساساتم را کنترل می‌کنم.", "Volatility", 1],
    ["دربارهٔ بسیاری از چیزها تردید می‌کنم.", "Withdrawal", 0],
    ["از آنچه هستم احساس رضایت می‌کنم.", "Withdrawal", 1],
    ["حالم به‌آسانی بالا و پایین می‌شود.", "Volatility", 0],
    ["به‌ندرت خونسردی‌ام را از دست می‌دهم.", "Volatility", 1],
    ["دربارهٔ موضوعات مختلف نگران می‌شوم.", "Withdrawal", 0],
    ["به‌راحتی خجالت‌زده نمی‌شوم.", "Withdrawal", 1],
    ["از چیزهای زیادی می‌ترسم.", "Withdrawal", 0],
    ["به‌راحتی آزرده‌خاطر نمی‌شوم.", "Volatility", 1]
  ]
};
const TRAITS = ['openness', 'conscientiousness', 'extraversion', 'agreeableness', 'neuroticism'];
// Interleave traits so neighbouring questions measure different traits.
const ITEMS = [];
for (let k = 0; k < 10; k++) TRAITS.forEach(t => {
  const r = BANK[t][k];
  ITEMS.push({id: ITEMS.length + 1, text: r[0], trait: t, aspect: r[1], reverse: r[2] === 1});
});
const N_ITEMS = ITEMS.length; // 50
const HEADERS = ['participant_id', 'text', ...TRAITS, 'questionnaire_id', 'text_hash',
                 ...ITEMS.map(q => 'Q' + String(q.id).padStart(3, '0'))];
const COL_HASH = HEADERS.indexOf('text_hash') + 1;

// Creates the private owner-only Sheet automatically (once per questionnaire version).
function ensureDataset_() {
  const props = PropertiesService.getScriptProperties();
  if (props.getProperty('SHEET_ID') && props.getProperty('QUESTIONNAIRE_VERSION') === QUESTIONNAIRE_VERSION) return;
  const lock = LockService.getScriptLock();
  lock.waitLock(30000);
  try {
    if (props.getProperty('SHEET_ID') && props.getProperty('QUESTIONNAIRE_VERSION') === QUESTIONNAIRE_VERSION) return;
    const book = SpreadsheetApp.create('داده‌های خصوصی پژوهش پنج عامل (' + QUESTIONNAIRE_VERSION + ')');
    const sheet = book.getSheets()[0];
    sheet.setName('BigFiveDataset');
    sheet.appendRow(HEADERS);
    sheet.setFrozenRows(1);
    props.setProperties({SHEET_ID: book.getId(), QUESTIONNAIRE_VERSION: QUESTIONNAIRE_VERSION,
                         DATASET_URL: book.getUrl()});
    Logger.log('Private dataset: ' + book.getUrl());
  } finally {
    lock.releaseLock();
  }
}

// Optional: run this once in the editor to see the Sheet link in the log.
function showDatasetUrl() {
  ensureDataset_();
  Logger.log('Private dataset: ' + PropertiesService.getScriptProperties().getProperty('DATASET_URL'));
}

// ---- Private CSV export for the researcher (protected by a secret token) ----
function getExportToken_() {
  const props = PropertiesService.getScriptProperties();
  let token = props.getProperty('EXPORT_TOKEN');
  if (!token) {
    token = (Utilities.getUuid() + Utilities.getUuid()).replace(/-/g, '');
    props.setProperty('EXPORT_TOKEN', token);
  }
  return token;
}

// Run once in the editor: the private export link appears in the Execution log.
function showExportUrl() {
  ensureDataset_();
  Logger.log('Export URL (keep secret): ' + ScriptApp.getService().getUrl() + '?export=' + getExportToken_());
}

function exportCsv_(token) {
  if (!token || token !== getExportToken_())
    return ContentService.createTextOutput('forbidden').setMimeType(ContentService.MimeType.TEXT);
  ensureDataset_();
  const rows = openSheet_().getDataRange().getValues();
  const esc = v => '"' + String(v === null || v === undefined ? '' : v).replace(/"/g, '""') + '"';
  const csv = rows.map(r => r.map(esc).join(',')).join('\r\n');
  return ContentService.createTextOutput(csv).setMimeType(ContentService.MimeType.CSV);
}

function doGet(e) {
  if (e && e.parameter && e.parameter.export !== undefined) return exportCsv_(e.parameter.export);
  return HtmlService.createHtmlOutputFromFile('Form')
    .setTitle('پرسش‌نامهٔ پژوهش پنج عامل شخصیت')
    .addMetaTag('viewport', 'width=device-width, initial-scale=1');
}

function getPublicQuestions() {
  let ready = false;
  if (COLLECTION_ENABLED === true) {
    try { ensureDataset_(); ready = true; } catch (e) { ready = false; }
  }
  return {open: ready, id: QUESTIONNAIRE_VERSION,
          questions: ITEMS.map(q => ({id: q.id, text: q.text}))};
}

function openSheet_() {
  return SpreadsheetApp.openById(PropertiesService.getScriptProperties().getProperty('SHEET_ID'))
    .getSheetByName('BigFiveDataset');
}

function submitSurvey(payload) {
  if (!getPublicQuestions().open) throw new Error('ثبت پاسخ فعلاً در دسترس نیست.');
  if (!payload || payload.questionnaire_id !== QUESTIONNAIRE_VERSION ||
      payload.adult !== true || payload.consent !== true || payload.first_participation !== true ||
      payload.website) throw new Error('نسخهٔ فرم، رضایت یا شرایط شرکت معتبر نیست.');
  const a = String(payload.writing1 || '').replace(/[\s\u200c]+/g, ' ').trim();
  const b = String(payload.writing2 || '').replace(/[\s\u200c]+/g, ' ').trim();
  if (a.length < 80 || a.length > 2500 || b.length < 80 || b.length > 2500 ||
      ((a + b).match(/[\u0600-\u06ff]/g) || []).length < 50)
    throw new Error('دو نوشتهٔ فارسی ۸۰ تا ۲۵۰۰ نویسه‌ای لازم است.');
  const contact = /[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}|https?:\/\/\S+|(?:\+?98|0)[0-9\u06f0-\u06f9\u0660-\u0669\s()-]{9,}/;
  if (contact.test(a) || contact.test(b)) throw new Error('اطلاعات تماس را از نوشته‌ها حذف کنید.');
  const answers = payload.answers;
  if (!answers || Object.keys(answers).length !== N_ITEMS) throw new Error('پاسخ همهٔ گویه‌ها لازم است.');
  const buckets = {};
  TRAITS.forEach(t => buckets[t] = []);
  const raw = [];
  ITEMS.forEach(q => {
    const value = answers[String(q.id)];
    if (!Number.isInteger(value) || value < 1 || value > 5)
      throw new Error('پاسخ گویهٔ ' + q.id + ' معتبر نیست.');
    buckets[q.trait].push(q.reverse ? 6 - value : value);
    raw.push(value);
  });
  const scores = TRAITS.map(t => {
    if (buckets[t].length !== 10) throw new Error('کلید نمره‌گذاری ناقص است.');
    return (buckets[t].reduce((s, v) => s + v, 0) / 10 - 1) / 4;
  });
  const text = a + '\n\n' + b;
  const bytes = Utilities.computeDigest(Utilities.DigestAlgorithm.SHA_256, text, Utilities.Charset.UTF_8);
  const hash = bytes.map(byte => ('0' + (byte & 255).toString(16)).slice(-2)).join('');
  const lock = LockService.getScriptLock();
  lock.waitLock(30000);
  try {
    const sheet = openSheet_();
    const count = sheet.getLastRow() - 1;
    if (count >= MAX_RESPONSES) throw new Error('ظرفیت جمع‌آوری پاسخ تکمیل شده است.');
    if (count && sheet.getRange(2, COL_HASH, count, 1).getValues().some(row => row[0] === hash))
      throw new Error('این نوشته پیش‌تر ثبت شده است.');
    const safeText = /^[=+\-@\t\r]/.test(text) ? "'" + text : text;
    const participantId = Utilities.getUuid();
    sheet.appendRow([participantId, safeText, ...scores,
                     QUESTIONNAIRE_VERSION, hash, ...raw]);
    SpreadsheetApp.flush();
    return {ok: true, id: participantId};
  } finally {
    lock.releaseLock();
  }
}
