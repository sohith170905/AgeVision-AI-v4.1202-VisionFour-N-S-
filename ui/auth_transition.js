/* Visual handoff only. Native Streamlit widgets remain the sole interactive forms. */
(() => {
    const surface = document.querySelector('.st-key-auth_entry_surface');
    if (!surface || window._agevisionAuthMotion?.surface === surface) return;
    window._agevisionAuthMotion?.destroy();
    const reduced = matchMedia('(prefers-reduced-motion: reduce)');
    const desktop = matchMedia('(min-width: 901px)');
    const easing = 'cubic-bezier(0.65, 0, 0.35, 1)';
    let active = null;
    let serial = 0;
    const routeOf = () => surface.querySelector('[data-auth-target]')?.dataset.authTarget;
    const viewOf = route => surface.querySelector('.st-key-auth-view-' + route);
    const formOf = view => view?.querySelector('[data-testid="stColumn"]:has(.auth-form-panel)');
    const brandOf = view => view?.querySelector('[data-testid="stColumn"]:has(.auth-brand)');

    function visualCopy(node) {
        const copy = node.cloneNode(true);
        copy.inert = true;
        copy.setAttribute('aria-hidden', 'true');
        const prefix = 'auth-motion-' + (++serial) + '-';
        const ids = new Map();
        for (const e of [copy, ...copy.querySelectorAll('*')]) {
            if (e.id) { ids.set(e.id, prefix + e.id); e.id = prefix + e.id; }
            e.removeAttribute('autofocus');
            for (const a of [...e.attributes]) if (a.name.startsWith('on')) e.removeAttribute(a.name);
            if (e.matches('input, textarea, select')) {
                e.value = '';
                e.removeAttribute('value');
                e.removeAttribute('name');
            }
            if (e.matches('button, a, input, textarea, select')) e.tabIndex = -1;
        }
        for (const e of [copy, ...copy.querySelectorAll('*')]) {
            for (const a of [...e.attributes]) {
                let value = a.value;
                for (const [oldId, newId] of ids) {
                    value = value.replaceAll('url(#' + oldId + ')', 'url(#' + newId + ')');
                    if (value === '#' + oldId) value = '#' + newId;
                }
                if (value !== a.value) e.setAttribute(a.name, value);
            }
        }
        return copy;
    }

    function preserveFormLayout(source, copy) {
        // The inert copy lives outside the split layout. Preserve its native
        // divider and inherited font family so its contents stay at the same coordinates.
        const style = getComputedStyle(source);
        for (const property of ['border-top', 'border-right', 'border-bottom', 'border-left', 'font-family']) {
            copy.style.setProperty(property, style.getPropertyValue(property), 'important');
        }
        // Auth CSS hides Streamlit's heading anchors inside .stApp. They must
        // stay hidden in the visual copy too, or they widen the centered title.
        for (const control of copy.querySelectorAll('[data-testid="stHeaderActionElements"], a[href^="#"]')) {
            control.style.setProperty('display', 'none', 'important');
        }
    }

    function place(copy, rect) {
        for (const [key, value] of Object.entries({position:'absolute', left:rect.left+'px', top:rect.top+'px', width:rect.width+'px', minWidth:rect.width+'px', maxWidth:rect.width+'px', height:rect.height+'px', margin:'0'})) {
            copy.style.setProperty(key.replace(/[A-Z]/g, c => '-' + c.toLowerCase()), value, 'important');
        }
    }

    function finish(focus = false) {
        const run = active;
        if (!run) return;
        active = null;
        run.animations.forEach(a => a.cancel());
        run.layer.remove();
        run.destinationBrand?.style.removeProperty('opacity');
        surface.removeAttribute('data-auth-busy');
        for (const view of surface.querySelectorAll('.st-key-auth-view-signin, .st-key-auth-view-register')) {
            view.inert = !view.classList.contains('st-key-auth-view-' + routeOf());
        }
        if (focus) {
            const heading = viewOf(routeOf())?.querySelector('.auth-form-title');
            if (heading) { heading.tabIndex = -1; heading.focus({preventScroll:true}); }
        }
    }

    function animate(run, node, frames, options) {
        const animation = node.animate(frames, {easing, fill:'both', ...options});
        if (run.startTime != null) animation.startTime = run.startTime;
        run.animations.push(animation);
        return animation;
    }

    function crossfadePromotionalCopy(run, destination) {
        const middle = run.movingBrand.querySelector('.auth-brand-middle');
        const incoming = destination.querySelector('.auth-brand-middle');
        if (!middle || !incoming) return;
        const origin = middle.getBoundingClientRect();
        const movingRect = run.movingBrand.getBoundingClientRect();
        const destinationRect = destination.getBoundingClientRect();
        const slots = ['.auth-brand-headline', '.auth-brand-desc', '.auth-brand-features']
            .map(selector => {
                const outgoing = middle.querySelector(selector);
                const next = incoming.querySelector(selector);
                return outgoing && next ? {outgoing, next, from:outgoing.getBoundingClientRect(), to:next.getBoundingClientRect()} : null;
            }).filter(Boolean);
        // Freeze the visual copy's flow so different headline lengths cannot shift other text.
        middle.style.setProperty('position', 'relative', 'important');
        middle.style.setProperty('box-sizing', 'border-box', 'important');
        middle.style.setProperty('height', origin.height + 'px', 'important');
        for (const {outgoing, next, from, to} of slots) {
            for (const [name, value] of Object.entries({position:'absolute', left:(from.left-origin.left)+'px', top:(from.top-origin.top)+'px', width:from.width+'px', margin:'0'})) {
                outgoing.style.setProperty(name, value, 'important');
            }
            const dx = (to.left-destinationRect.left) - (from.left-movingRect.left);
            const dy = (to.top-destinationRect.top) - (from.top-movingRect.top);
            animate(run, outgoing, [{transform:'translate(0, 0)'}, {transform:`translate(${dx}px, ${dy}px)`}], {duration:500});
            if (outgoing.matches('.auth-brand-features')) {
                const nextLabels = next.querySelectorAll('.auth-brand-feature-text');
                outgoing.querySelectorAll('.auth-brand-feature-text').forEach((label, i) => {
                    if (nextLabels[i]) changeCopy(label, nextLabels[i], 360, 420, 500);
                });
            } else if (outgoing.matches('.auth-brand-headline')) {
                changeCopy(outgoing, next, 140, 240, 430, 280);
            } else {
                changeCopy(outgoing, next, 220, 320, 450);
            }
        }
        function changeCopy(node, next, start, swap, end, reveal = swap) {
            if (node.innerHTML === next.innerHTML) return;
            // Each slot changes at zero opacity, while the other copy stays readable.
            // Branding, tagline and feature icons never fade; two text versions never overlap.
            animate(run, node, [{opacity:1}, {opacity:0}], {duration:swap-start, delay:start}).finished.then(() => {
                if (active !== run) return;
                node.innerHTML = next.innerHTML;
                animate(run, node, [{opacity:0}, {opacity:1}], {duration:end-reveal, delay:reveal});
            }).catch(() => {});
        }
    }

    function begin(target) {
        const view = viewOf(routeOf());
        const brand = brandOf(view), form = formOf(view);
        if (!brand || !form || reduced.matches || !desktop.matches) return;
        const layer = document.createElement('div');
        layer.className = 'auth-motion-layer st-key-auth-view-' + routeOf();
        layer.setAttribute('data-auth-motion-layer', 'waiting');
        layer.setAttribute('aria-hidden', 'true');
        layer.inert = true;
        const movingBrand = visualCopy(brand), outgoingForm = visualCopy(form);
        const origin = brand.getBoundingClientRect();
        place(movingBrand, origin);
        place(outgoingForm, form.getBoundingClientRect());
        preserveFormLayout(form, outgoingForm);
        layer.append(outgoingForm, movingBrand);
        document.body.append(layer);
        outgoingForm.scrollTop = form.scrollTop;
        active = {target, layer, movingBrand, outgoingForm, origin, animations:[], started:false};
        surface.setAttribute('data-auth-busy', 'waiting');
        view.inert = true;
        if (surface.contains(document.activeElement)) document.activeElement.blur();
    }

    function present() {
        const run = active;
        if (!run || run.started || routeOf() !== run.target) return;
        if (surface.querySelector('[data-testid="stException"]')) { finish(); return; }
        const view = viewOf(run.target);
        if (!view?.querySelector('[data-auth-ready]')) return;
        const brand = brandOf(view), form = formOf(view);
        if (!brand || !form) return;
        if (reduced.matches || !desktop.matches) { finish(true); return; }
        run.started = true;
        run.destinationBrand = brand;
        view.inert = true;
        brand.style.setProperty('opacity', '0', 'important');
        run.layer.style.background = 'transparent';
        run.layer.dataset.authMotionLayer = 'sliding';
        surface.setAttribute('data-auth-busy', 'sliding');
        run.startTime = document.timeline.currentTime;
        crossfadePromotionalCopy(run, brand);
        const dx = brand.getBoundingClientRect().left - run.origin.left;
        const slide = animate(run, run.movingBrand, [{transform:'translateX(0)'}, {transform:`translateX(${dx}px)`}], {duration:500});
        animate(run, run.outgoingForm, [{opacity:1}, {opacity:0}], {duration:360, delay:60});
        animate(run, form, [{opacity:0}, {opacity:1}], {duration:360, delay:120});
        slide.finished.then(() => { if (active === run) finish(true); }).catch(() => {});
    }

    function navigate(event) {
        const button = event.target.closest('button');
        if (!button) return;
        let target;
        if (button.closest('.st-key-auth_signin_to_register')) target = 'register';
        if (button.closest('.st-key-auth_register_back_home, .st-key-auth_register_to_signin')) target = 'signin';
        if (!target) return;
        if (active) { event.preventDefault(); event.stopImmediatePropagation(); return; }
        begin(target);
    }
    const resize = () => finish(false);
    surface.addEventListener('click', navigate, true);
    window.addEventListener('resize', resize);
    reduced.addEventListener('change', resize);
    const observer = new MutationObserver(present);
    observer.observe(surface, {childList:true, subtree:true});
    const lifecycle = new MutationObserver(() => {
        if (!surface.isConnected) window._agevisionAuthMotion?.destroy();
    });
    lifecycle.observe(surface.closest('[data-testid="stMain"]') || surface.parentElement, {childList:true, subtree:true});
    window._agevisionAuthMotion = {surface, destroy() {
        finish(false);
        observer.disconnect(); lifecycle.disconnect();
        surface.removeEventListener('click', navigate, true);
        window.removeEventListener('resize', resize);
        reduced.removeEventListener('change', resize);
        if (window._agevisionAuthMotion?.surface === surface) delete window._agevisionAuthMotion;
    }};
})();
