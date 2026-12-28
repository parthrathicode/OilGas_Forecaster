// Runs before the page is drawn, so a saved light theme does not flash dark first.
if (localStorage.getItem('gc-theme') === 'light') document.documentElement.dataset.theme = 'light'
